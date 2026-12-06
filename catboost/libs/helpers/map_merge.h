#pragma once

#include "exception.h"

#include <catboost/private/libs/index_range/index_range.h>

#include <library/cpp/threading/local_executor/local_executor.h>

#include <util/generic/vector.h>
#include <util/generic/utility.h>
#include <util/generic/ymath.h>

namespace NCB {

    /**
     * Processes data in parallel by blocks then merges results
     *  if there is only one block then there's no merge
     *
     * indexRange determine source data ranges for mapFunc input
     *   (mapFunc knows itself how source data is indexed)
     * mapFunc(blockIndexRange, blockOutput) processes data in range
     *   blockIndexRange and saves data to blockOutput
     *   should be able to handle empty index range (return valid blockOutput in this case)
     * mergeFunc(dst, addVector) adds addVector data to dst, it can modify addVector as it is no
     *   longer used after this call
     * maxBlocksInFlight bounds how many block outputs exist at once: blocks are mapped in windows of that
     *   many and each window is merged before the next is mapped. 0 means all blocks at once. The blocks
     *   are always merged in index order, so the result does not depend on the window size when mergeFunc
     *   adds its items in order.
     */
    template <class TOutput, class TMapFunc, class TMergeFunc>
    void MapMerge(
        NPar::ILocalExecutor* localExecutor,
        const IIndexRangesGenerator<int>& indexRangesGenerator,
        TMapFunc&& mapFunc, // void(NCB::TIndexRange, TOutput*)
        TMergeFunc&& mergeFunc, // void(TOutput*, TVector<TOutput>&&)
        TOutput* output,
        int maxBlocksInFlight = 0
    ) {
        int blockCount = indexRangesGenerator.RangesCount();

        if (blockCount == 0) {
            mapFunc(NCB::TIndexRange<int>(0), output);
        } else if (blockCount == 1) {
            mapFunc(indexRangesGenerator.GetRange(0), output);
        } else {
            const int window = (maxBlocksInFlight > 0) ? Min(maxBlocksInFlight, blockCount) : blockCount;
            for (int windowBegin = 0; windowBegin < blockCount; windowBegin += window) {
                const int windowEnd = Min(blockCount, windowBegin + window);
                // the first block is mapped into 'output' itself, the others into temporaries
                const int firstTemporaryBlock = (windowBegin == 0) ? 1 : windowBegin;
                TVector<TOutput> mapOutputs(windowEnd - firstTemporaryBlock);

                localExecutor->ExecRange(
                    [&](int blockId) {
                        mapFunc(
                            indexRangesGenerator.GetRange(blockId),
                            (blockId == 0) ? output : &(mapOutputs[blockId - firstTemporaryBlock])
                        );
                    },
                    windowBegin,
                    windowEnd,
                    NPar::TLocalExecutor::WAIT_COMPLETE
                );

                if (!mapOutputs.empty()) {
                    mergeFunc(output, std::move(mapOutputs));
                }
            }
        }
    }

}
