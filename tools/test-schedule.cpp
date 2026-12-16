#include "precomp.h"
// Keep the application's global definitions without calling its main function.
#define main unusedMinerEntry
#include "../rhminer/main.cpp"
#undef main

class ScheduleTest : public GlobalMiningPreset {
public:
    int run() {
        std::string params;
        const U64 minute = 60000;
        const U64 now = TimeGetMilliSec();
        if (m_devfeePercent != 1.0f || now < 2) return 1;
        if (UpdateToDevModeState(params) || IsInDevFeeMode()) return 2;
        if (m_nextDevFeeTimesMS.size() != 4) return 3;
        for (size_t i = 1; i < m_nextDevFeeTimesMS.size(); ++i)
            if (m_nextDevFeeTimesMS[i] <= m_nextDevFeeTimesMS[i-1] + 5 * minute) return 4;

        // Move the first deadline into the past without changing system time.
        m_nextDevFeeTimesMS.front() = now - 1;
        if (!UpdateToDevModeState(params) || !IsInDevFeeMode()) return 5;
        if (params != "fastpool.xyz\t10098\t1301415-71.0.1") return 6;
        if (m_endOfCurrentDevFeeTimesMS - m_currentDevFeeTimesMS != 228000) return 7;
        params = "_retry_";
        if (!UpdateToDevModeState(params) || params != "fastpool.xyz\t10098\t1301415-71.0.1") return 8;
        m_endOfCurrentDevFeeTimesMS = now - 1;
        if (!UpdateToDevModeState(params) || IsInDevFeeMode() || !params.empty()) return 9;
        if (m_nextDevFeeTimesMS.size() != 3) return 10;
        puts("Upstream 1% setting, time slots, destination, retry and exit verified offline.");
        return 0;
    }
};

int main() {
    ScheduleTest check;
    return check.run();
}
