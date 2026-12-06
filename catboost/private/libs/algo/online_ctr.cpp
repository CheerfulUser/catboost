#include "online_ctr.h"

#include "fold.h"
#include "index_hash_calcer.h"
#include "learn_context.h"
#include "scoring.h"
#include "tree_print.h"

#include <catboost/libs/helpers/array_subset.h>
#include <catboost/libs/helpers/exception.h>
#include <catboost/libs/helpers/mem_usage.h>
#include <catboost/libs/helpers/resource_constrained_executor.h>
#include <catboost/libs/model/ctr_value_table.h>
#include <catboost/libs/model/model.h>

#include <library/cpp/threading/local_executor/local_executor.h>

#include <util/generic/bitops.h>
#include <util/generic/scope.h>
#include <util/generic/utility.h>
#include <util/generic/variant.h>
#include <util/generic/xrange.h>
#include <util/system/mem_info.h>
#include <util/thread/singleton.h>

#include <numeric>


using namespace NCB;


void TOwnedOnlineCtr::DropEmptyData() {
    TVector<TProjection> emptyProjections;
    for (auto& projCtr : Data) {
        if (projCtr.second.IsEmpty()) {
            emptyProjections.emplace_back(projCtr.first);
        }
    }
    for (const auto& proj : emptyProjections) {
        Data.erase(proj);
    }
}


TConstArrayRef<ui8> TPrecomputedOnlineCtr::GetData(const TCtr& ctr, ui32 datasetIdx) const {
    Y_ASSERT(ctr.Projection.IsSingleCatFeature());
    const TOnlineCtrIdx onlineCtrIdx{
        SafeIntegerCast<i32>(ctr.Projection.CatFeatures[0]),
        ctr.CtrIdx,
        ctr.TargetBorderIdx,
        ctr.PriorIdx
    };

    const TQuantizedObjectsDataProvider& dataProvider
        = (datasetIdx == 0) ? *(Data.DataProviders.Learn) : *(Data.DataProviders.Test[datasetIdx - 1]);

    const IQuantizedFloatValuesHolder& column
        = **(dataProvider.GetNonPackedFloatFeature(Data.Meta.OnlineCtrIdxToFeatureIdx.at(onlineCtrIdx)));

    const TQuantizedFloatValuesHolder& columnImpl
        = dynamic_cast<const NCB::TQuantizedFloatValuesHolder&>(column);

    Y_ASSERT(columnImpl.GetBitsPerKey() == 8);
    TConstPtrArraySubset<ui8> arraySubset = columnImpl.GetArrayData<ui8>();
    Y_ASSERT(std::holds_alternative<TFullSubset<ui32>>(*arraySubset.GetSubsetIndexing()));
    return TConstArrayRef<ui8>(*arraySubset.GetSrc(), dataProvider.GetObjectCount());
}

void CalcNormalization(const TVector<float>& priors, TVector<float>* shift, TVector<float>* norm) {
    shift->yresize(priors.size());
    norm->yresize(priors.size());
    for (int i = 0; i < priors.ysize(); ++i) {
        float prior = priors[i];
        float left = Min(0.0f, prior);
        float right = Max(1.0f, prior);
        (*shift)[i] = -left;
        (*norm)[i] = (right - left);
    }
}


namespace {
    // Blocked 2-stage calculation director
    class TBlockedCalcer {
    public:
        explicit TBlockedCalcer(int blockSize)
            : BlockSize(blockSize) {
        }
        template <typename TCalc1, typename TCalc2>
        void Calc(TCalc1 calc1, TCalc2 calc2, int datasetIdx, int docCount) {
            for (int blockStart = 0; blockStart < docCount; blockStart += BlockSize) {
                const int nextBlockStart = Min<int>(docCount, blockStart + BlockSize);
                calc1(blockStart, nextBlockStart, datasetIdx);
                calc2(blockStart, nextBlockStart, datasetIdx);
            }
        }

    private:
        const int BlockSize;
    };
}

/* Quantized ctr values of a Borders or Buckets ctr for target borders [borderBegin, borderEnd) of a
 * target with more than two classes. Per leaf a running total and, per border in the range, a running count
 * of the earlier learn objects whose class is at most that border (Borders) or equals it (Buckets) are kept,
 * so the pass depends only on the borders requested and the result for a border does not depend on the
 * range it was expanded with.
 */
static void CalcOnlineCTRClassesRange(
    const TVector<size_t>& testOffsets,
    TConstArrayRef<ui32> leafIndices,
    size_t leafCount,
    const TVector<int>& permutedTargetClass,
    int borderBegin,
    int borderEnd,
    const TVector<float>& priors,
    int ctrBorderCount,
    ECtrType ctrType,
    ui32 ctrIdx,
    NCB::TScratchCache* scratchCache,
    IOnlineCtrProjectionDataWriter* writer) {

    Y_ASSERT(borderBegin < borderEnd);
    const int rangeBorderCount = borderEnd - borderBegin;
    const bool isBuckets = (ctrType == ECtrType::Buckets);

    TVector<float> shift;
    TVector<float> norm;
    CalcNormalization(priors, &shift, &norm);

    // per leaf: the total count followed by one count per border in the range
    const size_t countsPerLeaf = rangeBorderCount + 1;
    auto countsPtr = scratchCache->GetScratchBlob();
    Y_DEFER { scratchCache->ReleaseScratchBlob(countsPtr); };
    auto counts = PrepareScratchBlob<int>(leafCount * countsPerLeaf, countsPtr.Get());

    /* Each block writes one contiguous run per (border, prior) output column, so larger blocks mean longer
     * sequential writes. The per-block count buffer is rangeBorderCount * blockSize ints; keep it within
     * a fixed byte budget that fits the L2 cache and never below the minimum block.
     */
    constexpr int goodCountBufferByteBudget = 1 << 20;
    constexpr int minBlockSize = 128;
    const int blockSize = Max(minBlockSize, goodCountBufferByteBudget / (rangeBorderCount * (int)sizeof(int)));
    TVector<int> totalCountByDoc(blockSize);
    TVector<TVector<int>> goodCountByBorderByDoc(rangeBorderCount, TVector<int>(blockSize));

    auto calcGoodCounts = [&](int blockStart, int nextBlockStart, int datasetIdx) {
        const size_t docOffset = datasetIdx ? testOffsets[datasetIdx - 1] : 0;
        for (int docId = blockStart; docId < nextBlockStart; ++docId) {
            int* leafCounts = counts.data() + leafIndices[docOffset + docId] * countsPerLeaf;
            const int total = leafCounts[0];
            totalCountByDoc[docId - blockStart] = total;
            for (int k = 0; k < rangeBorderCount; ++k) {
                goodCountByBorderByDoc[k][docId - blockStart] = isBuckets ? leafCounts[1 + k] : total - leafCounts[1 + k];
            }

            if (datasetIdx == 0) {
                const int targetClass = permutedTargetClass[docId];
                ++leafCounts[0];
                if (isBuckets) {
                    const int k = targetClass - borderBegin;
                    if (k >= 0 && k < rangeBorderCount) {
                        ++leafCounts[1 + k];
                    }
                } else {
                    for (int k = Max(0, targetClass - borderBegin); k < rangeBorderCount; ++k) {
                        ++leafCounts[1 + k];
                    }
                }
            }
        }
    };

    auto calcCTRs = [&](int blockStart, int nextBlockStart, int datasetIdx) {
        for (int k = 0; k < rangeBorderCount; ++k) {
            for (int prior = 0; prior < priors.ysize(); ++prior) {
                const float priorX = priors[prior];
                const float shiftX = shift[prior];
                const float normX = norm[prior];
                const int* goodCountData = goodCountByBorderByDoc[k].data();
                ui8* featureData = writer->GetDataBuffer(ctrIdx, borderBegin + k, prior, datasetIdx).data();
                for (int docId = blockStart; docId < nextBlockStart; ++docId) {
                    featureData[docId] = CalcCTR(
                        goodCountData[docId - blockStart],
                        totalCountByDoc[docId - blockStart],
                        priorX,
                        shiftX,
                        normX,
                        ctrBorderCount);
                }
            }
        }
    };

    TBlockedCalcer calcer(blockSize);
    const size_t learnSampleCount = testOffsets[0];
    calcer.Calc(calcGoodCounts, calcCTRs, 0, learnSampleCount);
    for (size_t testIdx = 0; testIdx < testOffsets.size() - 1; ++testIdx) {
        const size_t testSampleCount = testOffsets[testIdx + 1] - testOffsets[testIdx];
        calcer.Calc(calcGoodCounts, calcCTRs, testIdx + 1, testSampleCount);
    }
}

static void CalcStatsForEachBlock(
    const NPar::ILocalExecutor::TExecRangeParams& ctrParallelizationParams,
    TConstArrayRef<ui32> enumeratedCatFeatures,
    TConstArrayRef<int> permutedTargetClass,
    NPar::ILocalExecutor* localExecutor,
    TArrayRef<TVector<TCtrHistory>> perBlockCtrs
) {
    const int blockCount = ctrParallelizationParams.GetBlockCount();
    const int blockSize = ctrParallelizationParams.GetBlockSize();
    localExecutor->ExecRange(
        [&] (int blockIdx) {
            const int blockStart = blockSize * blockIdx;
            const int nextBlockStart = Min(blockStart + blockSize, ctrParallelizationParams.LastId);
            TArrayRef<TCtrHistory> blockCtrsRef(perBlockCtrs[blockIdx]);
            Fill(blockCtrsRef.begin(), blockCtrsRef.end(), TCtrHistory{0, 0});
            for (int docIdx : xrange(blockStart, nextBlockStart)) {
                ++blockCtrsRef[enumeratedCatFeatures[docIdx]].N[permutedTargetClass[docIdx]];
            }
        },
        0,
        blockCount,
        NPar::TLocalExecutor::WAIT_COMPLETE
    );
}

static void SumCtrsFromBlocks(
    const NPar::ILocalExecutor::TExecRangeParams& valueBlockParams,
    NPar::ILocalExecutor* localExecutor,
    TArrayRef<TVector<TCtrHistory>> perBlockCtrs,
    TArrayRef<TCtrHistory> ctrs
) {
    const int blockCount = valueBlockParams.GetBlockCount();
    const int blockSize = valueBlockParams.GetBlockSize();
    localExecutor->ExecRange(
        [&] (int blockIdx) {
            const int blockStart = blockIdx * blockSize;
            const int nextBlockStart = Min<int>(blockStart + blockSize, valueBlockParams.LastId);
            Fill(ctrs.data() + blockStart, ctrs.data() + nextBlockStart, TCtrHistory{0, 0});
            for (auto& blockCtrs : perBlockCtrs) {
                TArrayRef<TCtrHistory> blockCtrsRef(blockCtrs);
                for (int idx : xrange(blockStart, nextBlockStart)) {
                    const TCtrHistory ctrOffset = blockCtrsRef[idx];
                    blockCtrsRef[idx] = ctrs[idx];
                    ctrs[idx].N[0] += ctrOffset.N[0];
                    ctrs[idx].N[1] += ctrOffset.N[1];
                }
            }
        },
        0,
        blockCount,
        NPar::TLocalExecutor::WAIT_COMPLETE
    );
}

static void CalcQuantizedCtrs(
    const NPar::ILocalExecutor::TExecRangeParams& ctrParallelizationParams,
    TConstArrayRef<ui32> enumeratedCatFeatures,
    TConstArrayRef<int> permutedTargetClass,
    TConstArrayRef<float> priors,
    TConstArrayRef<float> shifts,
    TConstArrayRef<float> norms,
    int ctrBorderCount,
    NPar::ILocalExecutor* localExecutor,
    NCB::TScratchCache* scratchCache,
    TArrayRef<TVector<TCtrHistory>> perBlockCtrs,
    ui32 ctrIdx,
    IOnlineCtrProjectionDataWriter* writer
) {
    constexpr int BlockSize = 1000;
    TBlockedCalcer calcer(BlockSize);

    const int blockCount = ctrParallelizationParams.GetBlockCount();
    const int blockSize = ctrParallelizationParams.GetBlockSize();
    const int docCount = ctrParallelizationParams.LastId;
    localExecutor->ExecRange(
        [&] (int blockIdx) {
            const TArrayRef<TCtrHistory> ctrArrSimple(perBlockCtrs[blockIdx]);
            auto totalCountPtr = scratchCache->GetScratchBlob();
            Y_DEFER { scratchCache->ReleaseScratchBlob(totalCountPtr); };
            auto totalCount = PrepareScratchBlob<int>(2 * BlockSize, totalCountPtr.Get());
            auto goodCount = totalCount.data() + BlockSize;

            int docOffset = blockSize * blockIdx;
            auto calcGoodCount = [&, totalCount = totalCount](int blockStart, int nextBlockStart, int /*datasetIdx*/) {
                for (int docIdx : xrange(blockStart, nextBlockStart)) {
                    auto& elem = ctrArrSimple[enumeratedCatFeatures[docOffset + docIdx]].N;
                    goodCount[docIdx - blockStart] = elem[1];
                    totalCount[docIdx - blockStart] = elem[0] + elem[1];
                    ++elem[permutedTargetClass[docOffset + docIdx]];
                }
            };

            auto calcCtrs = [&, totalCount = totalCount](int blockStart, int nextBlockStart, int datasetIdx) {
                for (int priorIdx : xrange(priors.ysize())) {
                    const float prior = priors[priorIdx];
                    const float shift = shifts[priorIdx];
                    const float norm = norms[priorIdx];
                    const int borderCount = ctrBorderCount;
                    ui8* featureData = writer->GetDataBuffer(
                        ctrIdx,
                        /*targetBorderIdx*/ 0,
                        priorIdx,
                        datasetIdx).data();
                    for (auto docIdx : xrange(blockStart, nextBlockStart)) {
                        featureData[docOffset + docIdx] = CalcCTR(
                            goodCount[docIdx - blockStart],
                            totalCount[docIdx - blockStart],
                            prior,
                            shift,
                            norm,
                            borderCount);
                    }
                }
            };

            calcer.Calc(
                calcGoodCount,
                calcCtrs,
                /*datasetIdx*/ 0,
                Min(blockSize, docCount - blockSize * blockIdx));
        },
        0,
        blockCount,
        NPar::TLocalExecutor::WAIT_COMPLETE
    );
}

static void CalcOnlineCTRSimple(
    const TVector<size_t>& testOffsets,
    TConstArrayRef<ui32> enumeratedCatFeatures,
    size_t uniqueValuesCount,
    const TVector<int>& permutedTargetClass,
    const TVector<float>& priors,
    int ctrBorderCount,
    ui32 ctrIdx,
    NPar::ILocalExecutor* localExecutor,
    NCB::TScratchCache* scratchCache,
    IOnlineCtrProjectionDataWriter* writer) {

    const int learnSampleCount = testOffsets[0];
    NPar::ILocalExecutor::TExecRangeParams ctrParallelizationParams(0, learnSampleCount);
    ctrParallelizationParams.SetBlockCount(localExecutor->GetThreadCount() + 1);

    const int bigBlockCount = ctrParallelizationParams.GetBlockCount();
    TVector<TVector<TCtrHistory>> perBlockCtrs;
    ResizeRank2(bigBlockCount, uniqueValuesCount, perBlockCtrs);
    CalcStatsForEachBlock(ctrParallelizationParams, enumeratedCatFeatures, permutedTargetClass, localExecutor, perBlockCtrs);

    NPar::ILocalExecutor::TExecRangeParams valueBlockParams(0, uniqueValuesCount);
    valueBlockParams.SetBlockSize(1 + 1000 / (localExecutor->GetThreadCount() + 1));

    TVector<TCtrHistory> ctrsForTest;
    ctrsForTest.yresize(uniqueValuesCount);
    SumCtrsFromBlocks(valueBlockParams, localExecutor, perBlockCtrs, ctrsForTest);

    TVector<float> shifts;
    TVector<float> norms;
    CalcNormalization(priors, &shifts, &norms);

    CalcQuantizedCtrs(
        ctrParallelizationParams,
        enumeratedCatFeatures,
        permutedTargetClass,
        priors,
        shifts,
        norms,
        ctrBorderCount,
        localExecutor,
        scratchCache,
        perBlockCtrs,
        ctrIdx,
        writer);

    constexpr int BlockSize = 1000;
    const TArrayRef<TCtrHistory> ctrArrSimple(ctrsForTest);
    auto totalCountPtr = scratchCache->GetScratchBlob();
    Y_DEFER { scratchCache->ReleaseScratchBlob(totalCountPtr); };
    auto totalCount = NCB::PrepareScratchBlob<int>(2 * BlockSize, totalCountPtr.Get());
    auto goodCount = totalCount.data() + BlockSize;

    auto calcGoodCount = [&, totalCount = totalCount](int blockStart, int nextBlockStart, int datasetIdx) {
        Y_ASSERT(datasetIdx >= 1);
        auto docOffset = testOffsets[datasetIdx - 1];
        for (int docIdx : xrange(blockStart, nextBlockStart)) {
            auto& elem = ctrArrSimple[enumeratedCatFeatures[docOffset + docIdx]].N;
            goodCount[docIdx - blockStart] = elem[1];
            totalCount[docIdx - blockStart] = elem[0] + elem[1];
        }
    };

    auto calcCtrs = [&, totalCount = totalCount](int blockStart, int nextBlockStart, int datasetIdx) {
        for (int priorIdx : xrange(priors.ysize())) {
            const float prior = priors[priorIdx];
            const float shift = shifts[priorIdx];
            const float norm = norms[priorIdx];
            ui8* featureData = writer->GetDataBuffer(
                ctrIdx,
                /*targetBorderIdx*/ 0,
                priorIdx,
                datasetIdx).data();
            for (int docIdx : xrange(blockStart, nextBlockStart)) {
                featureData[docIdx] = CalcCTR(
                    goodCount[docIdx - blockStart],
                    totalCount[docIdx - blockStart],
                    prior,
                    shift,
                    norm,
                    ctrBorderCount);
            }
        }
    };

    TBlockedCalcer calcer(BlockSize);

    for (size_t testIdx = 0; testIdx < testOffsets.size() - 1; ++testIdx) {
        const size_t testSampleCount = testOffsets[testIdx + 1] - testOffsets[testIdx];
        calcer.Calc(calcGoodCount, calcCtrs, testIdx + 1, testSampleCount);
    }
}

static void CalcOnlineCTRMean(
    const TVector<size_t>& testOffsets,
    TConstArrayRef<ui32> enumeratedCatFeatures,
    size_t leafCount,
    const TVector<int>& permutedTargetClass,
    int targetBorderCount,
    const TVector<float>& priors,
    int ctrBorderCount,
    ui32 ctrIdx,
    NCB::TScratchCache* scratchCache,
    IOnlineCtrProjectionDataWriter* writer) {

    TVector<float> shift;
    TVector<float> norm;
    CalcNormalization(priors, &shift, &norm);

    const int blockSize = 1000;
    TVector<float> sum(blockSize);
    TVector<int> count(blockSize);
    auto ctrArrMeanPtr = scratchCache->GetScratchBlob();
    Y_DEFER { scratchCache->ReleaseScratchBlob(ctrArrMeanPtr); };
    auto ctrArrMean = NCB::PrepareScratchBlob<TCtrMeanHistory>(leafCount, ctrArrMeanPtr.Get());

    auto calcCount = [&](int blockStart, int nextBlockStart, int datasetIdx) {
        auto docOffset = datasetIdx == 0 ? 0 : testOffsets[datasetIdx - 1];
        for (int docId = blockStart; docId < nextBlockStart; ++docId) {
            TCtrMeanHistory& elem = ctrArrMean[enumeratedCatFeatures[docOffset + docId]];
            sum[docId - blockStart] = elem.Sum;
            count[docId - blockStart] = elem.Count;
            if (docOffset == 0) {
                elem.Add(static_cast<float>(permutedTargetClass[docId]) / targetBorderCount);
            }
        }
    };

    auto calcCTRs = [&](int blockStart, int nextBlockStart, int datasetIdx) {
        for (int prior = 0; prior < priors.ysize(); ++prior) {
            const float priorX = priors[prior];
            const float shiftX = shift[prior];
            const float normX = norm[prior];
            ui8* featureData = writer->GetDataBuffer(
                ctrIdx,
                /*targetBorderIdx*/ 0,
                prior,
                datasetIdx).data();
            for (int docId = blockStart; docId < nextBlockStart; ++docId) {
                featureData[docId] = CalcCTR(
                    sum[docId - blockStart],
                    count[docId - blockStart],
                    priorX,
                    shiftX,
                    normX,
                    ctrBorderCount);
            }
        }
    };

    TBlockedCalcer calcer(blockSize);
    const size_t learnSampleCount = testOffsets[0];
    calcer.Calc(calcCount, calcCTRs, 0, learnSampleCount);
    for (size_t testIdx = 0; testIdx < testOffsets.size() - 1; ++testIdx) {
        const size_t testSampleCount = testOffsets[testIdx + 1] - testOffsets[testIdx];
        calcer.Calc(calcCount, calcCTRs, testIdx + 1, testSampleCount);
    }
}

static void CalcOnlineCTRCounter(
    const TVector<size_t>& testOffsets,
    const TVector<int>& counterCTRTotal,
    TConstArrayRef<ui32> enumeratedCatFeatures,
    int denominator,
    const TVector<float>& priors,
    int ctrBorderCount,
    ui32 ctrIdx,
    NCB::TScratchCache* scratchCache,
    IOnlineCtrProjectionDataWriter* writer) {

    TVector<float> shift;
    TVector<float> norm;
    CalcNormalization(priors, &shift, &norm);

    constexpr int BlockSize = 1000;
    auto ctrTotalPtr = scratchCache->GetScratchBlob();
    Y_DEFER { scratchCache->ReleaseScratchBlob(ctrTotalPtr); };
    auto ctrTotal = PrepareScratchBlob<int>(BlockSize, ctrTotalPtr.Get());

    auto calcTotal = [&, ctrTotal = ctrTotal](int blockStart, int nextBlockStart, int datasetIdx) {
        auto docOffset = datasetIdx ? testOffsets[datasetIdx - 1] : 0;
        for (int docId = blockStart; docId < nextBlockStart; ++docId) {
            const auto elemId = enumeratedCatFeatures[docOffset + docId];
            ctrTotal[docId - blockStart] = counterCTRTotal[elemId];
        }
    };

    auto calcCTRs = [&, ctrTotal = ctrTotal](int blockStart, int nextBlockStart, int datasetIdx) {
        for (int prior = 0; prior < priors.ysize(); ++prior) {
            const float priorX = priors[prior];
            const float shiftX = shift[prior];
            const float normX = norm[prior];
            const int totalCount = denominator;
            const int borderCount = ctrBorderCount;
            ui8* featureData = writer->GetDataBuffer(
                ctrIdx,
                /*targetBorderIdx*/ 0,
                prior,
                datasetIdx).data();
            for (int docId = blockStart; docId < nextBlockStart; ++docId) {
                featureData[docId] = CalcCTR(
                    ctrTotal[docId - blockStart],
                    totalCount,
                    priorX,
                    shiftX,
                    normX,
                    borderCount);
            }
        }
    };

    TBlockedCalcer calcer(BlockSize);
    const size_t learnSampleCount = testOffsets[0];
    calcer.Calc(calcTotal, calcCTRs, 0, learnSampleCount);
    for (size_t testIdx = 0; testIdx < testOffsets.size() - 1; ++testIdx) {
        const size_t testSampleCount = testOffsets[testIdx + 1] - testOffsets[testIdx];
        calcer.Calc(calcTotal, calcCTRs, testIdx + 1, testSampleCount);
    }
}

static inline void CountOnlineCTRTotal(
    TConstArrayRef<ui64> hashArr,
    int sampleCount,
    TVector<int>* counterCTRTotal) {

    for (int sampleIdx = 0; sampleIdx < sampleCount; ++sampleIdx) {
        const auto elemId = hashArr[sampleIdx];
        ++(*counterCTRTotal)[elemId];
    }
}

template <typename TValueType>
static void CopyCatColumnToHash(
    const IQuantizedCatValuesHolder& catColumn,
    const TFeaturesArraySubsetIndexing& featuresSubsetIndexing,
    NPar::ILocalExecutor* localExecutor,
    TValueType* hashArrView
) {
    TCloningParams cloningParams;
    cloningParams.SubsetIndexing = &featuresSubsetIndexing;
    auto cloned = catColumn.CloneWithNewSubsetIndexing(
        cloningParams,
        localExecutor
    );
    dynamic_cast<const IQuantizedCatValuesHolder*>(cloned.Get())->ParallelForEachBlock(
        localExecutor,
        [hashArrView] (size_t blockStartIdx, auto blockView) {
            auto hashArrViewPtr = hashArrView + blockStartIdx;
            for (auto i : xrange(blockView.size())) {
                hashArrViewPtr[i] = blockView[i] + 1;
            }
        },
        512);
}


/* Hash the projection over learn and test objects, reindex the hashes to dense leaf ids and store them as
 * the compact tier of dst, together with the per-leaf totals a Counter ctr needs. No columns are expanded.
 */
static void ComputeOnlineCtrLeafIndices(
    const TTrainingDataProviders& data,
    const TProjection& proj,
    const TVector<TCtrInfo>& ctrInfo,
    const NCB::TFeaturesArraySubsetIndexing& foldLearnPermutationFeaturesSubset,
    const NCatboostOptions::TCatFeatureParams& catFeatureParams,
    NPar::ILocalExecutor* localExecutor,
    NCB::TScratchCache* scratchCache,
    TOnlineCtrPerProjectionData* dst) {

    size_t learnSampleCount = data.Learn->GetObjectCount();
    size_t totalSampleCount = learnSampleCount + data.GetTestSampleCount();

    const auto& quantizedFeaturesInfo = *data.Learn->ObjectsData->GetQuantizedFeaturesInfo();

    auto hashArrPtr = scratchCache->GetScratchBlob();
    Y_DEFER { scratchCache->ReleaseScratchBlob(hashArrPtr); };
    auto hashArr = NCB::GrowScratchBlob<ui64>(totalSampleCount, hashArrPtr.Get());
    auto rehashHashVal = scratchCache->GetScratchHash();
    Y_DEFER { scratchCache->ReleaseScratchHash(rehashHashVal); };

    if (proj.IsSingleCatFeature()) {
        // Shortcut for simple ctrs
        auto catFeatureIdx = TCatFeatureIdx((ui32)proj.CatFeatures[0]);

        TArrayRef<ui64> hashArrView(hashArr);
        if (learnSampleCount > 0) {
            CopyCatColumnToHash(
                **data.Learn->ObjectsData->GetCatFeature(*catFeatureIdx),
                foldLearnPermutationFeaturesSubset,
                localExecutor,
                hashArrView.data()
            );
        }
        for (size_t docOffset = learnSampleCount, testIdx = 0;
             docOffset < totalSampleCount && testIdx < data.Test.size();
             ++testIdx)
        {
            const size_t testSampleCount = data.Test[testIdx]->GetObjectCount();
            CopyCatColumnToHash(
                **data.Test[testIdx]->ObjectsData->GetCatFeature(*catFeatureIdx),
                data.Test[testIdx]->ObjectsData->GetFeaturesArraySubsetIndexing(),
                localExecutor,
                hashArrView.data() + docOffset
            );
            docOffset += testSampleCount;
        }
        rehashHashVal->MakeEmpty(
            quantizedFeaturesInfo.GetUniqueValuesCounts(TCatFeatureIdx(proj.CatFeatures[0])).OnLearnOnly
        );
    } else {
        ParallelFill<ui64>(/*fillValue*/0, /*blockSize*/Nothing(), localExecutor, MakeArrayRef(hashArr));
        CalcHashes(
            proj,
            *data.Learn->ObjectsData,
            foldLearnPermutationFeaturesSubset,
            nullptr,
            hashArr.begin(),
            hashArr.begin() + learnSampleCount,
            localExecutor);
        for (size_t docOffset = learnSampleCount, testIdx = 0;
             docOffset < totalSampleCount && testIdx < data.Test.size();
             ++testIdx)
        {
            const size_t testSampleCount = data.Test[testIdx]->GetObjectCount();
            CalcHashes(
                proj,
                *data.Test[testIdx]->ObjectsData,
                data.Test[testIdx]->ObjectsData->GetFeaturesArraySubsetIndexing(),
                nullptr,
                hashArr.begin() + docOffset,
                hashArr.begin() + docOffset + testSampleCount,
                localExecutor);
            docOffset += testSampleCount;
        }
        size_t approxBucketsCount = 1;
        for (auto cf : proj.CatFeatures) {
            approxBucketsCount *= quantizedFeaturesInfo.GetUniqueValuesCounts(TCatFeatureIdx(cf)).OnLearnOnly;
            if (approxBucketsCount > learnSampleCount) {
                break;
            }
        }
        rehashHashVal->MakeEmpty(Min(learnSampleCount, approxBucketsCount));
    }
    ui64 topSize = catFeatureParams.CtrLeafCountLimit;
    if (proj.IsSingleCatFeature() && catFeatureParams.StoreAllSimpleCtrs) {
        topSize = Max<ui64>();
    }
    auto leafCount = ComputeReindexHash(
        topSize,
        rehashHashVal.Get(),
        hashArr.begin(),
        hashArr.begin() + learnSampleCount);

    TOnlineCtrUniqValuesCounts uniqValuesCounts;
    uniqValuesCounts.CounterCount = uniqValuesCounts.Count = leafCount;

    for (size_t docOffset = learnSampleCount, testIdx = 0;
         docOffset < totalSampleCount && testIdx < data.Test.size();
         ++testIdx)
    {
        const size_t testSampleCount = data.Test[testIdx]->GetObjectCount();
        leafCount = UpdateReindexHash(
            rehashHashVal.Get(),
            hashArr.begin() + docOffset,
            hashArr.begin() + docOffset + testSampleCount);
        docOffset += testSampleCount;
    }

    TVector<int> counterCTRTotal;
    int counterCTRDenominator = 0;
    if (AnyOf(
            ctrInfo.begin(),
            ctrInfo.end(),
            [] (const auto& info) { return info.Type == ECtrType::Counter; }))
    {
        counterCTRTotal.resize(leafCount);
        int sampleCount = learnSampleCount;
        if (catFeatureParams.CounterCalcMethod == ECounterCalc::Full) {
            uniqValuesCounts.CounterCount = leafCount;
            sampleCount = hashArr.size();
        }
        CountOnlineCTRTotal(hashArr, sampleCount, &counterCTRTotal);
        counterCTRDenominator = *MaxElement(counterCTRTotal.begin(), counterCTRTotal.end());
    }

    dst->LeafIndices.yresize(totalSampleCount);
    ui32* leafIndicesData = dst->LeafIndices.data();
    for (size_t docIdx = 0; docIdx < totalSampleCount; ++docIdx) {
        leafIndicesData[docIdx] = static_cast<ui32>(hashArr[docIdx]);
    }
    dst->LeafCount = SafeIntegerCast<ui32>(leafCount);
    dst->UniqValuesCounts = uniqValuesCounts;
    dst->CounterTotal = std::move(counterCTRTotal);
    dst->CounterDenominator = counterCTRDenominator;
}


/* Expand the quantized columns of ctr ctrIdx for target borders [borderBegin, borderEnd), all priors, from
 * the compact tier of src into writer.
 */
static void ExpandOnlineCtrColumns(
    const TTrainingDataProviders& data,
    const TVector<TCtrInfo>& ctrInfo,
    const TVector<TVector<int>>& foldLearnTargetClass,
    const TVector<int>& foldTargetClassesCount,
    ui32 ctrIdx,
    int borderBegin,
    int borderEnd,
    NPar::ILocalExecutor* localExecutor,
    NCB::TScratchCache* scratchCache,
    const TOnlineCtrPerProjectionData& src,
    IOnlineCtrProjectionDataWriter* writer) {

    const TVector<size_t>& testOffsets = data.CalcTestOffsets();
    TConstArrayRef<ui32> leafIndices = src.LeafIndices;
    const size_t leafCount = src.LeafCount;

    const ECtrType ctrType = ctrInfo[ctrIdx].Type;
    const ui32 classifierId = ctrInfo[ctrIdx].TargetClassifierIdx;
    const int targetClassesCount = foldTargetClassesCount[classifierId];
    const int targetBorderCount = GetTargetBorderCount(ctrInfo[ctrIdx], targetClassesCount);
    const ui32 ctrBorderCount = ctrInfo[ctrIdx].BorderCount;
    const auto& priors = ctrInfo[ctrIdx].Priors;

    Y_ASSERT(0 <= borderBegin && borderBegin < borderEnd && borderEnd <= targetBorderCount);
    writer->AllocateCtrData(ctrIdx, targetBorderCount, priors.size(), borderBegin, borderEnd);

    if (ctrType == ECtrType::Borders && targetClassesCount == SIMPLE_CLASSES_COUNT) {
        CalcOnlineCTRSimple(
            testOffsets,
            leafIndices,
            leafCount,
            foldLearnTargetClass[classifierId],
            priors,
            ctrBorderCount,
            ctrIdx,
            localExecutor,
            scratchCache,
            writer);
    } else if (ctrType == ECtrType::BinarizedTargetMeanValue) {
        CalcOnlineCTRMean(
            testOffsets,
            leafIndices,
            leafCount,
            foldLearnTargetClass[classifierId],
            targetClassesCount - 1,
            priors,
            ctrBorderCount,
            ctrIdx,
            scratchCache,
            writer);
    } else if (ctrType == ECtrType::Buckets ||
            (ctrType == ECtrType::Borders && targetClassesCount > SIMPLE_CLASSES_COUNT)) {
        CalcOnlineCTRClassesRange(
            testOffsets,
            leafIndices,
            leafCount,
            foldLearnTargetClass[classifierId],
            borderBegin,
            borderEnd,
            priors,
            ctrBorderCount,
            ctrType,
            ctrIdx,
            scratchCache,
            writer);
    } else {
        Y_ASSERT(ctrType == ECtrType::Counter);
        CalcOnlineCTRCounter(
            testOffsets,
            src.CounterTotal,
            leafIndices,
            src.CounterDenominator,
            priors,
            ctrBorderCount,
            ctrIdx,
            scratchCache,
            writer);
    }
}


class TOnlineCtrPerProjectionDataWriter final : public IOnlineCtrProjectionDataWriter {
public:
    TOnlineCtrPerProjectionDataWriter(
        TConstArrayRef<NCB::TIndexRange<size_t>> datasetsObjectRanges,
        TOnlineCtrPerProjectionData* dst
    )
        : DatasetsObjectRanges(datasetsObjectRanges)
        , Dst(dst)
    {}

    void SetUniqValuesCounts(const TOnlineCtrUniqValuesCounts& uniqValuesCounts) override {
        Dst->UniqValuesCounts = uniqValuesCounts;
    }

    void AllocateData(size_t ctrCount) override {
        if (Dst->Feature.size() < ctrCount) {
            Dst->Feature.resize(ctrCount);
        }
    }

    // call after AllocateData has been called
    void AllocateCtrData(
        size_t ctrIdx,
        size_t targetBorderCount,
        size_t priorCount,
        size_t borderBegin,
        size_t borderEnd) override {

        auto& ctrData = Dst->Feature[ctrIdx];
        // SetSizes drops every column, so size the array once and keep the columns of other borders
        if (ctrData.GetXSize() != priorCount || ctrData.GetYSize() != targetBorderCount) {
            ctrData.SetSizes(priorCount, targetBorderCount);
        }
        if (!DatasetsObjectRanges.empty()) {
            auto totalSampleCount = DatasetsObjectRanges.back().End;
            for (auto targetBorderIdx : xrange(borderBegin, borderEnd)) {
                for (auto priorIdx : xrange(priorCount)) {
                    ctrData[targetBorderIdx][priorIdx].yresize(totalSampleCount);
                }
            }
        }
    }

    TArrayRef<ui8> GetDataBuffer(int ctrIdx, int targetBorderIdx, int priorIdx, int datasetIdx) override {
        ui8* allDataPtr = Dst->Feature[ctrIdx][targetBorderIdx][priorIdx].data();
        return TArrayRef<ui8>(
            allDataPtr + DatasetsObjectRanges[datasetIdx].Begin,
            allDataPtr + DatasetsObjectRanges[datasetIdx].End
        );
    }

private:
    TConstArrayRef<NCB::TIndexRange<size_t>> DatasetsObjectRanges;
    TOnlineCtrPerProjectionData* Dst;
};


void EnsureOnlineCtrLeafIndices(
    const TTrainingDataProviders& data,
    const TFold& fold,
    const TProjection& proj,
    TLearnContext* ctx,
    TOwnedOnlineCtr* onlineCtrStorage) {

    auto& projectionData = onlineCtrStorage->Data[proj];
    if (projectionData.HasLeafIndices()) {
        return;
    }
    ComputeOnlineCtrLeafIndices(
        data,
        proj,
        ctx->CtrsHelper.GetCtrInfo(proj),
        fold.LearnPermutationFeaturesSubset,
        ctx->Params.CatFeatureParams.Get(),
        ctx->LocalExecutor,
        &ctx->ScratchCache,
        &projectionData);
}

// expand every run of not yet expanded borders of ctrIdx within [borderBegin, borderEnd)
static void ExpandMissingOnlineCtrColumns(
    const TTrainingDataProviders& data,
    const TFold& fold,
    TLearnContext* ctx,
    TOwnedOnlineCtr* onlineCtrStorage,
    const TVector<TCtrInfo>& ctrInfo,
    TOnlineCtrPerProjectionData* projectionData,
    ui32 ctrIdx,
    int borderBegin,
    int borderEnd) {

    const int targetBorderCount = GetTargetBorderCount(
        ctrInfo[ctrIdx],
        fold.TargetClassesCount[ctrInfo[ctrIdx].TargetClassifierIdx]);
    if (borderEnd < 0 || borderEnd > targetBorderCount) {
        borderEnd = targetBorderCount;
    }
    borderBegin = Max(0, borderBegin);

    TOnlineCtrPerProjectionDataWriter writer(onlineCtrStorage->DatasetsObjectRanges, projectionData);
    int runBegin = borderBegin;
    while (runBegin < borderEnd) {
        if (projectionData->HasExpandedColumns(ctrIdx, runBegin)) {
            ++runBegin;
            continue;
        }
        const int runLimit = Min(borderEnd, runBegin + ONLINE_CTR_BORDERS_PER_EXPANSION);
        int runEnd = runBegin + 1;
        while (runEnd < runLimit && !projectionData->HasExpandedColumns(ctrIdx, runEnd)) {
            ++runEnd;
        }
        ExpandOnlineCtrColumns(
            data,
            ctrInfo,
            fold.LearnTargetClass,
            fold.TargetClassesCount,
            ctrIdx,
            runBegin,
            runEnd,
            ctx->LocalExecutor,
            &ctx->ScratchCache,
            *projectionData,
            &writer);
        runBegin = runEnd;
    }
}

void EnsureOnlineCtrColumns(
    const TTrainingDataProviders& data,
    const TFold& fold,
    const TProjection& proj,
    TLearnContext* ctx,
    TOwnedOnlineCtr* onlineCtrStorage,
    ui32 ctrIdx,
    int borderBegin,
    int borderEnd) {

    EnsureOnlineCtrLeafIndices(data, fold, proj, ctx, onlineCtrStorage);
    auto& projectionData = onlineCtrStorage->Data.at(proj);
    const auto& ctrInfo = ctx->CtrsHelper.GetCtrInfo(proj);
    if (projectionData.Feature.size() < ctrInfo.size()) {
        projectionData.Feature.resize(ctrInfo.size());
    }
    ExpandMissingOnlineCtrColumns(
        data,
        fold,
        ctx,
        onlineCtrStorage,
        ctrInfo,
        &projectionData,
        ctrIdx,
        borderBegin,
        borderEnd);
    onlineCtrStorage->Touch(proj);
}

void ComputeOnlineCTRs(
    const TTrainingDataProviders& data,
    const TFold& fold,
    const TProjection& proj,
    TLearnContext* ctx,
    TOwnedOnlineCtr* onlineCtrStorage) {

    EnsureOnlineCtrLeafIndices(data, fold, proj, ctx, onlineCtrStorage);
    auto& projectionData = onlineCtrStorage->Data.at(proj);
    const auto& ctrInfo = ctx->CtrsHelper.GetCtrInfo(proj);
    if (projectionData.Feature.size() < ctrInfo.size()) {
        projectionData.Feature.resize(ctrInfo.size());
    }
    ctx->LocalExecutor->ExecRange(
        [&] (int ctrIdx) {
            ExpandMissingOnlineCtrColumns(
                data,
                fold,
                ctx,
                onlineCtrStorage,
                ctrInfo,
                &projectionData,
                ctrIdx,
                /*borderBegin*/ 0,
                /*borderEnd*/ -1);
        },
        0,
        ctrInfo.ysize(),
        NPar::TLocalExecutor::WAIT_COMPLETE);
    onlineCtrStorage->Touch(proj);
}

void ReleaseOnlineCtrColumns(
    TOwnedOnlineCtr* onlineCtrStorage,
    const TProjection& proj,
    ui32 ctrIdx,
    int borderBegin,
    int borderEnd) {

    auto& projectionData = onlineCtrStorage->Data.at(proj);
    if (ctrIdx >= projectionData.Feature.size()) {
        return;
    }
    auto& ctrData = projectionData.Feature[ctrIdx];
    const int lastBorder = Min<int>(borderEnd, ctrData.GetYSize());
    for (int targetBorderIdx = Max(0, borderBegin); targetBorderIdx < lastBorder; ++targetBorderIdx) {
        for (size_t priorIdx = 0; priorIdx < ctrData.GetXSize(); ++priorIdx) {
            TVector<ui8>().swap(ctrData[targetBorderIdx][priorIdx]);
        }
    }
}

void CalcFinalCtrsImpl(
    const ECtrType ctrType,
    const ui64 ctrLeafCountLimit,
    const TVector<int>& targetClass,
    TConstArrayRef<float> targets,
    const ui32 totalSampleCount,
    int targetClassesCount,
    TVector<ui64>* hashArr,
    TCtrValueTable* result) {

    Y_ASSERT(hashArr->size() == (size_t)totalSampleCount);

    size_t leafCount = 0;
    {
        TDenseHash<ui64, ui32> tmpHash;
        leafCount = ComputeReindexHash(
            ctrLeafCountLimit,
            &tmpHash,
            hashArr->begin(),
            hashArr->begin() + totalSampleCount);
        auto hashIndexBuilder = result->GetIndexHashBuilder(leafCount);
        for (const auto& kv : tmpHash) {
            hashIndexBuilder.SetIndex(kv.first, kv.second);
        }
    }

    TArrayRef<int> ctrIntArray;
    TArrayRef<TCtrMeanHistory> ctrMean;
    if (ctrType == ECtrType::BinarizedTargetMeanValue || ctrType == ECtrType::FloatTargetMeanValue) {
        ctrMean = result->AllocateBlobAndGetArrayRef<TCtrMeanHistory>(leafCount);
    } else if (ctrType == ECtrType::Counter || ctrType == ECtrType::FeatureFreq) {
        ctrIntArray = result->AllocateBlobAndGetArrayRef<int>(leafCount);
        result->CounterDenominator = 0;
    } else {
        result->TargetClassesCount = targetClassesCount;
        ctrIntArray = result->AllocateBlobAndGetArrayRef<int>(leafCount * targetClassesCount);
    }


    int targetBorderCount = targetClassesCount - 1;
    auto hashArrPtr = hashArr->data();
    for (ui32 z = 0; z < totalSampleCount; ++z) {
        const ui64 elemId = hashArrPtr[z];
        if (ctrType == ECtrType::BinarizedTargetMeanValue) {
            TCtrMeanHistory& elem = ctrMean[elemId];
            elem.Add(static_cast<float>(targetClass[z]) / targetBorderCount);
        } else if (ctrType == ECtrType::Counter || ctrType == ECtrType::FeatureFreq) {
            ++ctrIntArray[elemId];
        } else if (ctrType == ECtrType::FloatTargetMeanValue) {
            TCtrMeanHistory& elem = ctrMean[elemId];
            elem.Add(targets[z]);
        } else {
            TArrayRef<int> elem = MakeArrayRef(
                ctrIntArray.data() + targetClassesCount * elemId,
                targetClassesCount);
            ++elem[targetClass[z]];
        }
    }

    if (ctrType == ECtrType::Counter) {
        result->CounterDenominator = *MaxElement(ctrIntArray.begin(), ctrIntArray.end());
    }
    if (ctrType == ECtrType::FeatureFreq) {
        result->CounterDenominator = static_cast<int>(totalSampleCount);
    }
}


static void CalcFinalCtrs(
    const ECtrType ctrType,
    const TProjection& projection,
    const TDatasetDataForFinalCtrs& datasetDataForFinalCtrs,
    const NCB::TFeaturesArraySubsetIndexing& learnFeaturesSubsetIndexing,
    const NCB::TPerfectHashedToHashedCatValuesMap& perfectHashedToHashedCatValuesMap,
    int targetBorderClassifierIdx,
    ui64 ctrLeafCountLimit,
    bool storeAllSimpleCtr,
    ECounterCalc counterCalcMethod,
    TCtrValueTable* result,
    NPar::ILocalExecutor* localExecutor) {

    ui32 learnSampleCount = datasetDataForFinalCtrs.Data.Learn->GetObjectCount();
    ui32 totalSampleCount = learnSampleCount;
    if (ctrType == ECtrType::Counter && counterCalcMethod == ECounterCalc::Full) {
        totalSampleCount += datasetDataForFinalCtrs.Data.GetTestSampleCount();
    }
    TVector<ui64> hashArr(totalSampleCount);
    CalcHashes(
        projection,
        *datasetDataForFinalCtrs.Data.Learn->ObjectsData,
        learnFeaturesSubsetIndexing,
        &perfectHashedToHashedCatValuesMap,
        hashArr.begin(),
        hashArr.begin() + learnSampleCount,
        localExecutor
    );
    if (totalSampleCount > learnSampleCount) {
        ui64* testHashBegin = hashArr.begin() + learnSampleCount;
        for (const auto& testDataPtr : datasetDataForFinalCtrs.Data.Test) {
            ui64* testHashEnd = testHashBegin + testDataPtr->GetObjectCount();
            CalcHashes(
                projection,
                *testDataPtr->ObjectsData,
                testDataPtr->ObjectsData->GetFeaturesArraySubsetIndexing(),
                &perfectHashedToHashedCatValuesMap,
                testHashBegin,
                testHashEnd,
                localExecutor);
            testHashBegin = testHashEnd;
        }
    }

    if (projection.IsSingleCatFeature() && storeAllSimpleCtr) {
        ctrLeafCountLimit = Max<ui64>();
    }
    CalcFinalCtrsImpl(
        ctrType,
        ctrLeafCountLimit,
        NeedTargetClassifier(ctrType) ?
            (**datasetDataForFinalCtrs.LearnTargetClass)[targetBorderClassifierIdx] : TVector<int>(),
        (*datasetDataForFinalCtrs.Targets)[(**datasetDataForFinalCtrs.TargetClassifiers)[targetBorderClassifierIdx].GetTargetId()],
        totalSampleCount,
        NeedTargetClassifier(ctrType) ?
            (**datasetDataForFinalCtrs.TargetClassesCount)[targetBorderClassifierIdx] : 0,
        &hashArr,
        result
    );
}

static ui64 EstimateCalcFinalCtrsCpuRamUsage(
    const ECtrType ctrType,
    const TTrainingDataProviders& data,
    int targetClassesCount,
    ui64 ctrLeafCountLimit,
    ECounterCalc counterCalcMethod) {

    ui64 cpuRamUsageEstimate = 0;

    ui32 totalSampleCount = data.Learn->GetObjectCount();
    if (ctrType == ECtrType::Counter && counterCalcMethod == ECounterCalc::Full) {
        totalSampleCount += data.GetTestSampleCount();
    }
    // for hashArr in CalcFinalCtrs
    cpuRamUsageEstimate += sizeof(ui64)*totalSampleCount;

    ui64 reindexHashRamLimit =
        sizeof(TDenseHash<ui64,ui32>::value_type)*FastClp2(totalSampleCount*2);

    // data for temporary vector to calc top
    ui64 computeReindexHashTopRamLimit = (ctrLeafCountLimit < totalSampleCount) ?
        sizeof(std::pair<ui64, ui32>)*totalSampleCount : 0;

    // CalcFinalCtrsImpl stage 1
    ui64 computeReindexHashRamLimit = reindexHashRamLimit + computeReindexHashTopRamLimit;

    ui64 reindexHashAfterComputeSizeLimit = Min<ui64>(ctrLeafCountLimit, totalSampleCount);

    ui64 reindexHashAfterComputeRamLimit =
        sizeof(TDenseHash<ui64,ui32>::value_type)*FastClp2(reindexHashAfterComputeSizeLimit*2);


    ui64 indexBucketsRamLimit = (sizeof(NCatboost::TBucket) *
         NCatboost::TDenseIndexHashBuilder::GetProperBucketsCount(reindexHashAfterComputeSizeLimit));

    // CalcFinalCtrsImplstage 2
    ui64 buildingHashIndexRamLimit = reindexHashAfterComputeRamLimit + indexBucketsRamLimit;

    ui64 ctrBlobRamLimit = 0;
    if (ctrType == ECtrType::BinarizedTargetMeanValue || ctrType == ECtrType::FloatTargetMeanValue) {
        ctrBlobRamLimit = sizeof(TCtrMeanHistory)*reindexHashAfterComputeSizeLimit;
    } else if (ctrType == ECtrType::Counter || ctrType == ECtrType::FeatureFreq) {
        ctrBlobRamLimit = sizeof(int)*reindexHashAfterComputeSizeLimit;
    } else {
        ctrBlobRamLimit = sizeof(int)*(reindexHashAfterComputeSizeLimit * targetClassesCount);
    }

    // CalcFinalCtrsImplstage 3
    ui64 fillingCtrBlobRamLimit = indexBucketsRamLimit + ctrBlobRamLimit;

    // max usage is max of CalcFinalCtrsImpl 3 stages
    cpuRamUsageEstimate += Max(computeReindexHashRamLimit, buildingHashIndexRamLimit, fillingCtrBlobRamLimit);

    return cpuRamUsageEstimate;
}

void CalcFinalCtrsAndSaveToModel(
    ui64 cpuRamLimit,
    const THashMap<TFeatureCombination, TProjection>& featureCombinationToProjectionMap,
    const TDatasetDataForFinalCtrs& datasetDataForFinalCtrs,
    const NCB::TPerfectHashedToHashedCatValuesMap& perfectHashedToHashedCatValuesMap,
    ui64 ctrLeafCountLimit,
    bool storeAllSimpleCtrs,
    ECounterCalc counterCalcMethod,
    const TVector<TModelCtrBase>& usedCtrBases,
    std::function<void(TCtrValueTable&& table)>&& asyncCtrValueTableCallback,
    NPar::ILocalExecutor* localExecutor) {

    CATBOOST_DEBUG_LOG << "Started parallel calculation of " << usedCtrBases.size() << " unique ctrs" << Endl;

    TMaybe<TFeaturesArraySubsetIndexing> permutedLearnFeaturesSubsetIndexing;
    const TFeaturesArraySubsetIndexing* learnFeaturesSubsetIndexing = nullptr;
    if (datasetDataForFinalCtrs.LearnPermutation) {
        permutedLearnFeaturesSubsetIndexing = Compose(
            datasetDataForFinalCtrs.Data.Learn->ObjectsData->GetFeaturesArraySubsetIndexing(),
            **datasetDataForFinalCtrs.LearnPermutation);
        learnFeaturesSubsetIndexing = &*permutedLearnFeaturesSubsetIndexing;
    } else {
        learnFeaturesSubsetIndexing =
            &datasetDataForFinalCtrs.Data.Learn->ObjectsData->GetFeaturesArraySubsetIndexing();
    }


    ui64 cpuRamUsage = NMemInfo::GetMemInfo().RSS;
    OutputWarningIfCpuRamUsageOverLimit(cpuRamUsage, cpuRamLimit);

    {
        NCB::TResourceConstrainedExecutor finalCtrExecutor(
            "CPU RAM",
            cpuRamLimit - Min(cpuRamLimit, cpuRamUsage),
            true,
            localExecutor);

        const auto& layout = *datasetDataForFinalCtrs.Data.Learn->MetaInfo.FeaturesLayout;

        auto ctrTableGenerator = [&] (const TModelCtrBase& ctr) -> TCtrValueTable {
            TCtrValueTable resTable;
            CalcFinalCtrs(
                ctr.CtrType,
                featureCombinationToProjectionMap.at(ctr.Projection),
                datasetDataForFinalCtrs,
                *learnFeaturesSubsetIndexing,
                perfectHashedToHashedCatValuesMap,
                ctr.TargetBorderClassifierIdx,
                ctrLeafCountLimit,
                storeAllSimpleCtrs,
                counterCalcMethod,
                &resTable,
                localExecutor);
            resTable.ModelCtrBase = ctr;
            CATBOOST_DEBUG_LOG << "Finished CTR: " << ctr.CtrType << " "
                << BuildDescription(layout, ctr.Projection) << Endl;
            return resTable;
        };

        for (const auto& ctr : usedCtrBases) {
            finalCtrExecutor.Add(
                {
                    EstimateCalcFinalCtrsCpuRamUsage(
                        ctr.CtrType,
                        datasetDataForFinalCtrs.Data,
                        NeedTargetClassifier(ctr.CtrType) ?
                            (**datasetDataForFinalCtrs.TargetClassesCount)[ctr.TargetBorderClassifierIdx]
                            : 0,
                        ctrLeafCountLimit,
                        counterCalcMethod
                    ),
                    [&asyncCtrValueTableCallback, &ctrTableGenerator, &ctr] () {
                        auto table = ctrTableGenerator(ctr);
                        asyncCtrValueTableCallback(std::move(table));
                    }
                }
            );
        }

        finalCtrExecutor.ExecTasks();
    }

    CATBOOST_DEBUG_LOG << "CTR calculation finished" << Endl;
}

