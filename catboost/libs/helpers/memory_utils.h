#pragma once

#include <cstddef>
#include <util/generic/strbuf.h>
#include <util/system/types.h>

namespace NCB {
    size_t ToAllocationSize(size_t size);
}

bool IsInfinity(const TStringBuf value);

ui64 ParseMemorySizeDescription(TStringBuf memSizeDescription);

/* Returns configuredLimit if it is finite, otherwise the amount of RAM the process can actually use:
 * the cgroup memory limit on Linux when one is set, else the total physical memory.
 */
ui64 GetEffectiveCpuRamLimit(ui64 configuredLimit);
