#pragma once

#include "projection.h"
#include "split.h"

#include <catboost/libs/data/columns.h>
#include <catboost/libs/data/ctrs.h>
#include <catboost/libs/data/data_provider.h>
#include <catboost/libs/data/quantized_features_info.h>
#include <catboost/libs/model/online_ctr.h>
#include <catboost/libs/model/target_classifier.h>

#include <catboost/private/libs/index_range/index_range.h>
#include <catboost/private/libs/algo_helpers/scratch_cache.h>

#include <library/cpp/containers/2d_array/2d_array.h>

#include <util/generic/array_ref.h>
#include <util/generic/fwd.h>
#include <util/generic/hash.h>
#include <util/generic/maybe.h>
#include <util/generic/algorithm.h>
#include <util/generic/ptr.h>
#include <util/generic/utility.h>
#include <util/system/types.h>
#include <util/system/yassert.h>

#include <atomic>
#include <functional>



class TCtrHelper;
class TCtrValueTable;
class TFold;
class TLearnContext;

namespace NCB {
    template <class TSize>
    class TArraySubsetIndexing;
}

namespace NCatboostOptions {
    class TCatFeatureParams;
}

namespace NPar {
    class ILocalExecutor;
}


const int SIMPLE_CLASSES_COUNT = 2;

/* Target borders of one ctr are expanded this many at a time. One expansion pass over the objects keeps a
 * count table of leafCount * (borders + 1) ints, so the cap bounds that scratch while the per-border
 * increment of the pass stays amortized.
 */
constexpr int ONLINE_CTR_BORDERS_PER_EXPANSION = 16;


class TOnlineCtrBase : public TThrRefBase {
public:
    virtual ~TOnlineCtrBase() = default;

    virtual NCB::TOnlineCtrUniqValuesCounts GetUniqValuesCounts(const TProjection& projection) const = 0;

    /* BorderCount in ctr is not used here
     * datasetIdx means 0 - learn, 1 - eval #0, 2 - eval #1 ...
     */
    virtual TConstArrayRef<ui8> GetData(const TCtr& ctr, ui32 datasetIdx) const = 0;
};

struct IOnlineCtrProjectionDataWriter {
    virtual ~IOnlineCtrProjectionDataWriter() = default;

    virtual void SetUniqValuesCounts(const NCB::TOnlineCtrUniqValuesCounts& uniqValuesCounts) = 0;

    virtual void AllocateData(size_t ctrCount) = 0;

    /* call after AllocateData has been called
      allocates the columns of target borders [borderBegin, borderEnd) for all priors
      it must be thread-safe to call concurrently for different ctrIdx
     */
    virtual void AllocateCtrData(
        size_t ctrIdx,
        size_t targetBorderCount,
        size_t priorCount,
        size_t borderBegin,
        size_t borderEnd) = 0;

    virtual TArrayRef<ui8> GetDataBuffer(int ctrIdx, int targetBorderIdx, int priorIdx, int datasetIdx) = 0;
};


/* Online ctr data of one projection in two tiers.
 *
 * The compact tier is the dense leaf index of every learn and test object for this projection: the
 * hashed and reindexed combination of its categorical features. Every ctr column can be expanded from it
 * and the per-object target classes without hashing again.
 *
 * The expanded tier holds the quantized ctr values that scoring and index calculation read, one byte per
 * object per (ctr, target border, prior). A border's columns are empty until that border is expanded, so
 * a projection with many target borders need not hold all its columns at once.
 */
struct TOnlineCtrPerProjectionData {
    NCB::TOnlineCtrUniqValuesCounts UniqValuesCounts;
    TVector<TArray2D<TVector<ui8>>> Feature; // Feature[ctrIdx][targetBorderIdx][priorIdx][docIdx]

    TVector<ui32> LeafIndices; // [docIdx] over learn then test objects
    ui32 LeafCount = 0;
    TVector<int> CounterTotal; // [leafIdx], filled when the projection has a Counter ctr
    int CounterDenominator = 0;

    ui64 LastUsed = 0; // value of TOwnedOnlineCtr::UsageClock when this projection was last computed or read

public:
    bool HasLeafIndices() const {
        return !LeafIndices.empty();
    }

    bool HasExpandedColumns(size_t ctrIdx, size_t targetBorderIdx) const {
        if (ctrIdx >= Feature.size()) {
            return false;
        }
        const auto& ctrData = Feature[ctrIdx];
        return (targetBorderIdx < ctrData.GetYSize())
            && (ctrData.GetXSize() > 0)
            && !ctrData[targetBorderIdx][0].empty();
    }

    bool IsEmpty() const {
        return Feature.empty() && LeafIndices.empty();
    }

    size_t GetExpandedDataSize() const {
        size_t size = 0;
        for (const auto& ctrData : Feature) {
            for (size_t borderIdx = 0; borderIdx < ctrData.GetYSize(); ++borderIdx) {
                for (size_t priorIdx = 0; priorIdx < ctrData.GetXSize(); ++priorIdx) {
                    size += ctrData[borderIdx][priorIdx].size();
                }
            }
        }
        return size;
    }

    size_t GetCompactDataSize() const {
        return LeafIndices.size() * sizeof(ui32) + CounterTotal.size() * sizeof(int);
    }

    void ClearExpandedColumns() {
        Feature.clear();
    }

    void Clear() {
        Feature.clear();
        LeafIndices.clear();
        LeafCount = 0;
        CounterTotal.clear();
        CounterDenominator = 0;
    }
};


class TOwnedOnlineCtr final : public TOnlineCtrBase {
public:
    THashMap<TProjection, TOnlineCtrPerProjectionData> Data;
    TVector<NCB::TIndexRange<size_t>> DatasetsObjectRanges;

private:
    std::atomic<ui64> UsageClock{0};

public:
    // mark a projection as just used; safe to call concurrently for different projections
    void Touch(const TProjection& projection) {
        Data.at(projection).LastUsed = ++UsageClock;
    }

    /* Drop computed projections, both tiers, least recently used first, until at most maxProjections
     * remain and at least bytesToFree bytes have been released. Returns the number of bytes released.
     */
    size_t EvictLeastRecentlyUsed(size_t maxProjections, size_t bytesToFree) {
        TVector<std::pair<ui64, const TProjection*>> computed;
        for (const auto& projectionAndData : Data) {
            if (!projectionAndData.second.IsEmpty()) {
                computed.emplace_back(projectionAndData.second.LastUsed, &projectionAndData.first);
            }
        }
        Sort(computed.begin(), computed.end());
        size_t freed = 0;
        size_t remaining = computed.size();
        for (const auto& lastUsedAndProjection : computed) {
            if (remaining <= maxProjections && freed >= bytesToFree) {
                break;
            }
            auto& projectionData = Data.at(*lastUsedAndProjection.second);
            freed += GetProjectionDataSize(projectionData);
            projectionData.Clear();
            --remaining;
        }
        return freed;
    }

    NCB::TOnlineCtrUniqValuesCounts GetUniqValuesCounts(const TProjection& projection) const override {
        return Data.at(projection).UniqValuesCounts;
    }

    TConstArrayRef<ui8> GetData(const TCtr& ctr, ui32 datasetIdx) const override {
        const auto& column = Data.at(
            ctr.Projection
        ).Feature[ctr.CtrIdx][ctr.TargetBorderIdx][ctr.PriorIdx];
        Y_ASSERT(!column.empty()); // the border must have been expanded by EnsureOnlineCtrColumns
        const ui8* allDataPtr = column.data();
        return TConstArrayRef<ui8>(
            allDataPtr + DatasetsObjectRanges[datasetIdx].Begin,
            allDataPtr + DatasetsObjectRanges[datasetIdx].End
        );
    }

    void EnsureProjectionInData(const TProjection& projection) {
        Data[projection];
    }

    // bytes held by both tiers of one projection
    static size_t GetProjectionDataSize(const TOnlineCtrPerProjectionData& projectionData) {
        return projectionData.GetExpandedDataSize() + projectionData.GetCompactDataSize();
    }

    // bytes held by the expanded ctr columns of a projection, 0 if it is not in the cache
    size_t GetExpandedDataSize(const TProjection& projection) const {
        const auto* projectionData = Data.FindPtr(projection);
        return projectionData ? projectionData->GetExpandedDataSize() : 0;
    }

    // bytes held by all computed ctr columns
    size_t GetDataSize() const {
        size_t size = 0;
        for (const auto& projectionAndData : Data) {
            size += GetProjectionDataSize(projectionAndData.second);
        }
        return size;
    }

    // bytes held by the largest computed projection, an estimate of the next computation's footprint
    size_t GetMaxProjectionDataSize() const {
        size_t size = 0;
        for (const auto& projectionAndData : Data) {
            size = Max(size, GetProjectionDataSize(projectionAndData.second));
        }
        return size;
    }

    void DropEmptyData();
};


struct TPrecomputedOnlineCtr final : public TOnlineCtrBase {
public:
    NCB::TPrecomputedOnlineCtrData Data;

public:
    NCB::TOnlineCtrUniqValuesCounts GetUniqValuesCounts(const TProjection& projection) const override {
        Y_ASSERT(projection.IsSingleCatFeature());
        return Data.Meta.ValuesCounts.at(projection.CatFeatures[0]);
    }

    TConstArrayRef<ui8> GetData(const TCtr& ctr, ui32 datasetIdx) const override;
};


inline ui8 CalcCTR(float countInClass, int totalCount, float prior, float shift, float norm, int borderCount) {
    float ctr = (countInClass + prior) / (totalCount + 1);
    return (ctr + shift) / norm * borderCount;
}

void CalcNormalization(const TVector<float>& priors, TVector<float>* shift, TVector<float>* norm);


/* Compute the compact tier (leaf indices) of proj in onlineCtrStorage if it is not there yet.
 * No ctr columns are expanded.
 */
void EnsureOnlineCtrLeafIndices(
    const NCB::TTrainingDataProviders& data,
    const TFold& fold,
    const TProjection& proj,
    TLearnContext* ctx,
    TOwnedOnlineCtr* onlineCtrStorage
);

/* Expand the columns of ctr ctrIdx for target borders [borderBegin, borderEnd), all priors, computing the
 * compact tier first if needed. borderEnd < 0 means all borders. Borders that are already expanded are kept.
 */
void EnsureOnlineCtrColumns(
    const NCB::TTrainingDataProviders& data,
    const TFold& fold,
    const TProjection& proj,
    TLearnContext* ctx,
    TOwnedOnlineCtr* onlineCtrStorage,
    ui32 ctrIdx,
    int borderBegin = 0,
    int borderEnd = -1
);

// Expand all columns of all ctrs of proj, computing the compact tier first if needed.
void ComputeOnlineCTRs(
    const NCB::TTrainingDataProviders& data,
    const TFold& fold,
    const TProjection& proj,
    TLearnContext* ctx,
    TOwnedOnlineCtr* onlineCtrStorage
);

// Free the expanded columns of ctr ctrIdx for target borders [borderBegin, borderEnd); keeps the compact tier.
void ReleaseOnlineCtrColumns(
    TOwnedOnlineCtr* onlineCtrStorage,
    const TProjection& proj,
    ui32 ctrIdx,
    int borderBegin,
    int borderEnd
);


struct TDatasetDataForFinalCtrs {
    NCB::TTrainingDataProviders Data;

    TMaybe<const NCB::TArraySubsetIndexing<ui32>*> LearnPermutation;

    // permuted according to LearnPermutation if it is defined
    TMaybe<TVector<TConstArrayRef<float>>> Targets;

    // class data needed only if any of used ctrs need target classifier

    // permuted according to LearnPermutation if it is defined
    TMaybe<const TVector<TVector<int>>*> LearnTargetClass; // [targetBorderClassifierIdx][objectIdx]
    TMaybe<const TVector<int>*> TargetClassesCount; // [targetBorderClassifierIdx]
    TMaybe<const TVector<TTargetClassifier>*> TargetClassifiers; // [targetBorderClassifierIdx]
};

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
    NPar::ILocalExecutor* localExecutor
);
