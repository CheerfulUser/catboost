#pragma once

#include "scratch_cache.h"

#include <catboost/private/libs/algo/calc_score_cache.h>

#include <util/generic/array_ref.h>
#include <util/generic/vector.h>


template <class T>
class TDataRefOptionalHolder {
public:
    TDataRefOptionalHolder() = default;

    // Buf not used, init from external data
    explicit TDataRefOptionalHolder(TArrayRef<T> extData)
        : Data(extData) {}

    // noninitializing
    explicit TDataRefOptionalHolder(size_t size) {
        Buf.yresize(size);
        Data = TArrayRef<T>(Buf);
    }

    // noninitializing, memory borrowed from scratchCache and returned to it on destruction
    TDataRefOptionalHolder(size_t size, NCB::TScratchCache* scratchCache)
        : Blob(scratchCache->GetScratchBlob())
        , ScratchCache(scratchCache)
    {
        Data = NCB::GrowScratchBlob<T>(size, Blob.Get());
    }

    TDataRefOptionalHolder(const TDataRefOptionalHolder&) = delete;
    TDataRefOptionalHolder& operator=(const TDataRefOptionalHolder&) = delete;

    TDataRefOptionalHolder(TDataRefOptionalHolder&& rhs) noexcept {
        MoveFrom(std::move(rhs));
    }

    TDataRefOptionalHolder& operator=(TDataRefOptionalHolder&& rhs) noexcept {
        if (this != &rhs) {
            ReleaseBlob();
            MoveFrom(std::move(rhs));
        }
        return *this;
    }

    ~TDataRefOptionalHolder() {
        ReleaseBlob();
    }

    bool NonInited() const {
        return Data.data() == nullptr;
    }

    TArrayRef<T> GetData() {
        return Data;
    }

    TConstArrayRef<T> GetData() const {
        return Data;
    }

private:
    void MoveFrom(TDataRefOptionalHolder&& rhs) {
        Data = rhs.Data;
        Buf = std::move(rhs.Buf);
        Blob = std::move(rhs.Blob);
        ScratchCache = rhs.ScratchCache;
        rhs.Data = TArrayRef<T>();
        rhs.Blob.Reset();
        rhs.ScratchCache = nullptr;
    }

    void ReleaseBlob() {
        if (ScratchCache && Blob) {
            ScratchCache->ReleaseScratchBlob(std::move(Blob));
        }
        Blob.Reset();
        ScratchCache = nullptr;
    }

private:
    TArrayRef<T> Data;
    TVector<T> Buf;
    TAtomicSharedPtr<TVector<ui8>> Blob;
    NCB::TScratchCache* ScratchCache = nullptr;
};

using TBucketStatsRefOptionalHolder = TDataRefOptionalHolder<TBucketStats>;

/* A helper function that returns calculated ctr values for this projection
   (== feature or feature combination) from cache.
*/
inline const TOnlineCtrBase& GetCtr(
    const std::tuple<const TOnlineCtrBase&, const TOnlineCtrBase&>& allCtrs,
    const TProjection& proj
) {
    static const constexpr size_t OnlineSingleCtrsIndex = 0;
    static const constexpr size_t OnlineCTRIndex = 1;
    return proj.HasSingleFeature() ? std::get<OnlineSingleCtrsIndex>(allCtrs)
                                   : std::get<OnlineCTRIndex>(allCtrs);
}
