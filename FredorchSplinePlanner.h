// FredorchSplinePlanner.h
//
// Header-only utility for planning discrete device-position / device-speed
// segments (a "spline") that approximate a continuous funscript trajectory
// on the Fredorch F21S positional actuator.
//
// The actuator supports:
//   - A finite set of discrete device positions (from fredorch_data::positions_data,
//     typically multiples of 10: 10, 20, 30, ..., 150, optionally up to 200 for Pro).
//   - A finite set of discrete speeds (from fredorch_data::speeds_data, indices 0..N-1,
//     mapped to real mm/s values via calibration).
//
// Position mapping (non-linear, through real mm calibration):
//
//   ORIGINAL funscript pos (0..100):
//     pos == 0   -> max extension (fully extended) -> device pos == g_max_device_pos
//     pos == 100 -> home position (fully retracted) -> device pos == 0
//
//   INVERTED .second = 100 - pos (0..100):
//     .second == 0   -> home position (fully retracted) -> device pos == 0
//     .second == 100 -> max extension (fully extended)  -> device pos == g_max_device_pos
//
//   Mapping chain:
//     .second (inverted) <-> mm (real travel, from fd.positions_data)
//                        <-> device_pos (grid value, <= g_max_device_pos)
//
// The DP (Viterbi / Bellman) searches over the discrete grid of device
// positions and speed indices to find the chain of segments that:
//   - minimises the RMSE of intermediate boundary positions vs. the reference
//   - minimises the final time deviation (threshold-based: 0 inside the
//     threshold, quadratic growth beyond)
//   - respects a HARD direction constraint on the 2nd derivative: the
//     device speed must follow the same monotonic direction as the
//     reference speed (accelerating or decelerating)
//   - supports hold (full stop) sections: horizontal segments with
//     dev_speed == DEVICE_STOP_SPEED and duration >= minPlateauMs
//   - enforces minimum segment durations
//
// All code, comments, and log text are in ENGLISH per project spec
// (.roo/rules/agents.md).

#pragma once

// Workaround: windows.h (included earlier in main.cpp) defines function-like
// min/max macros that break textual uses of std::min / std::max. Undef them
// while this header's inline functions are parsed, then restore them at the
// very end so the rest of main.cpp (which relies on the bare min/max macros)
// keeps compiling.
#ifdef max
#undef max
#define FSP_PLANNER_RESTORE_MAX 1
#endif
#ifdef min
#undef min
#define FSP_PLANNER_RESTORE_MIN 1
#endif

#include <QPair>
#include <QString>
#include <QDebug>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace FredorchSplinePlanner
{
    // -----------------------------------------------------------------
    // Segment descriptor (output of the DP)
    // -----------------------------------------------------------------
    // Sentinel speed: emulated full stop. A segment with
    // dev_speed == DEVICE_STOP_SPEED is a horizontal section (the device
    // holds its position); its duration is carried in time_ms and is
    // >= minPlateauMs of the planning call that produced it.
    constexpr int DEVICE_STOP_SPEED = -1;

    struct Segment
    {
        int dev_pos   = 0;    // device position (from fd.positions_data grid)
        int dev_speed = 0;    // speed index (0..N-1 into fd.speeds_data), or DEVICE_STOP_SPEED
        double time_ms = 0.0; // computed segment duration (ms)
    };

    // -----------------------------------------------------------------
    // Non-linear mapping helpers
    // -----------------------------------------------------------------
    // positions: fd.positions_data — sorted ascending in device_pos,
    //            each entry is (device_pos, real_mm).
    // speeds:    fd.speeds_data  — sorted ascending in speed index,
    //            each entry is (speed_index, real_mm_per_second).

    // Real mm travel distance for a (possibly non-grid) device position.
    // Linear interpolation between calibration points; linear extrapolation
    // beyond the last calibrated point.
    inline double mmForDevPos(const std::vector<QPair<int, double>>& positions, double devPos)
    {
        if (devPos <= 0.0 || positions.empty()) return 0.0;

        double prevDev = 0.0, prevMm = 0.0;
        for (const auto& pt : positions)
        {
            const double curDev = static_cast<double>(pt.first);
            const double curMm  = pt.second;
            if (devPos <= curDev)
            {
                const double denom = std::max(1e-6, curDev - prevDev);
                const double t = (devPos - prevDev) / denom;
                return prevMm + t * (curMm - prevMm);
            }
            prevDev = curDev;
            prevMm  = curMm;
        }

        // Linear extrapolation above the last calibrated point
        if (positions.size() >= 2)
        {
            const auto& p1 = positions[positions.size() - 2];
            const auto& p2 = positions.back();
            const double slope = (p2.second - p1.second)
                               / std::max(1.0, static_cast<double>(p2.first - p1.first));
            return p2.second + (devPos - p2.first) * slope;
        }
        return prevMm;
    }

    // Total real mm travel distance for the user-configured maximum device
    // position (g_max_device_pos).
    inline double mmTotal(const std::vector<QPair<int, double>>& positions, int maxDev)
    {
        return mmForDevPos(positions, static_cast<double>(maxDev));
    }

    // Inverse: device position (continuous) for a given real mm distance.
    inline double devPosForMmContinuous(const std::vector<QPair<int, double>>& positions, double mm)
    {
        if (mm <= 0.0 || positions.empty()) return 0.0;

        double prevMm = 0.0, prevDev = 0.0;
        for (const auto& pt : positions)
        {
            const double curMm  = pt.second;
            const double curDev = static_cast<double>(pt.first);
            if (mm <= curMm)
            {
                const double denom = std::max(1e-6, curMm - prevMm);
                const double t = (mm - prevMm) / denom;
                return prevDev + t * (curDev - prevDev);
            }
            prevMm  = curMm;
            prevDev = curDev;
        }

        // Linear extrapolation above the last calibrated point
        if (positions.size() >= 2)
        {
            const auto& p1 = positions[positions.size() - 2];
            const auto& p2 = positions.back();
            const double slope = static_cast<double>(p2.first - p1.first)
                               / std::max(1e-6, p2.second - p1.second);
            return p2.first + (mm - p2.second) * slope;
        }
        return prevDev;
    }

    // Inverse: device position (snapped to the discrete grid from
    // fd.positions_data, clamped to [0, maxDev]) for a given real mm.
    inline int devPosForMm(const std::vector<QPair<int, double>>& positions,
                           double mm, int maxDev)
    {
        if (mm <= 0.0) return 0;
        const double mt = mmTotal(positions, maxDev);
        if (mt > 1e-6 && mm >= mt) return maxDev;

        double devContinuous = devPosForMmContinuous(positions, mm);
        devContinuous = std::clamp(devContinuous, 0.0, static_cast<double>(maxDev));

        int best = 0;
        double bestDist = std::abs(0.0 - devContinuous);
        for (const auto& pt : positions)
        {
            if (pt.first > maxDev) break;
            const double d = std::abs(static_cast<double>(pt.first) - devContinuous);
            if (d < bestDist)
            {
                bestDist = d;
                best = pt.first;
            }
        }
        return std::clamp(best, 0, maxDev);
    }

    // funscript .second (0..100, inverted) for a given device position.
    inline double secondForDevPos(const std::vector<QPair<int, double>>& positions,
                                  double devPos, int maxDev)
    {
        const double mt = mmTotal(positions, maxDev);
        if (mt <= 1e-6) return 0.0;
        return 100.0 * mmForDevPos(positions, devPos) / mt;
    }

    // Device position (snapped to grid) for a given funscript .second.
    inline int devPosForSecond(const std::vector<QPair<int, double>>& positions,
                               double second, int maxDev)
    {
        const double mt = mmTotal(positions, maxDev);
        if (mt <= 1e-6) return 0;
        const double mm = std::clamp(second, 0.0, 100.0) / 100.0 * mt;
        return devPosForMm(positions, mm, maxDev);
    }

    // -----------------------------------------------------------------
    // Segment timing
    // -----------------------------------------------------------------
    inline double calcSegmentTimeMs(const std::vector<QPair<int, double>>& positions,
                                    const std::vector<QPair<int, double>>& speeds,
                                    int fromDev, int toDev, int speedIdx)
    {
        if (fromDev == toDev || speeds.empty()) return 0.0;
        const int s = std::clamp(speedIdx, 0, static_cast<int>(speeds.size()) - 1);
        const double v = speeds[s].second;
        if (v <= 1e-6) return 1e9;
        const double distMm = std::abs(
            mmForDevPos(positions, static_cast<double>(toDev)) -
            mmForDevPos(positions, static_cast<double>(fromDev)));
        return (distMm / v) * 1000.0;
    }

    // -----------------------------------------------------------------
    // Reference-curve sampling
    // -----------------------------------------------------------------
    inline double sampleOriginSecondAt(const std::vector<QPair<int, double>>& origin, int t)
    {
        if (origin.empty()) return 0.0;
        if (t <= origin.front().first) return origin.front().second;
        if (t >= origin.back().first)  return origin.back().second;

        auto it = std::lower_bound(
            origin.begin(), origin.end(), t,
            [](const QPair<int, double>& a, int t) { return a.first < t; });

        if (it == origin.begin()) return it->second;
        if (it == origin.end())   return std::prev(it)->second;

        const auto& p2 = *it;
        const auto& p1 = *std::prev(it);
        const double dt = static_cast<double>(p2.first - p1.first);
        if (dt <= 1e-6) return p2.second;
        const double alpha = static_cast<double>(t - p1.first) / dt;
        return p1.second + alpha * (p2.second - p1.second);
    }

    // -----------------------------------------------------------------
    // Discrete position grid
    // -----------------------------------------------------------------
    inline std::vector<int> gridBetween(const std::vector<QPair<int, double>>& positions,
                                        int a, int b, int maxDev)
    {
        std::vector<int> grid;
        const int lo = std::min(a, b);
        const int hi = std::max(a, b);
        for (const auto& pt : positions)
        {
            if (pt.first > maxDev) break;
            if (pt.first >= lo && pt.first <= hi)
                grid.push_back(pt.first);
        }
        if (lo <= 0 && (grid.empty() || grid.front() != 0))
            grid.insert(grid.begin(), 0);
        if (grid.empty() || grid.front() != lo)
            grid.insert(grid.begin(), lo);
        if (grid.back() != hi)
            grid.push_back(hi);
        std::sort(grid.begin(), grid.end());
        grid.erase(std::unique(grid.begin(), grid.end()), grid.end());
        if (a > b) std::reverse(grid.begin(), grid.end());
        return grid;
    }

    // -----------------------------------------------------------------
    // DP (Viterbi / Bellman) for one half-stroke — NO RELAXATION
    // -----------------------------------------------------------------
    // Plans a sequence of numSegs segments that move the device from
    // posStart to posEnd in the time window [tStart, tEnd], approximating
    // the shape encoded in `origin`.
    //
    // Cost function (computed only on the final step):
    //   finalCost = wShape * RMSE + timeCost
    //   RMSE = sqrt( sum(shapeErr_k^2) / (numSteps - 1) )  [intermediate boundaries only]
    //   timeCost = 0 if |accumTime - totalMs| <= maxTimeDeviationMs
    //            = wTime * (|accumTime - totalMs| - maxTimeDeviationMs)^2 otherwise
    //
    // Hard constraints (transitions that violate these are simply skipped):
    //   - Direction constraint: device speed monotonicity must match the
    //     reference speed monotonicity (based on refSpeedAtStep)
    //   - Minimum segment duration
    //   - Strict position monotonicity per segment
    //
    // No hold (stop) sections: use planHalfStrokeDPHoldZones for that.
    // Returns true if a valid chain was found; outSegments is filled.
    inline bool planHalfStrokeDP(
        const std::vector<QPair<int, double>>& positions,
        const std::vector<QPair<int, double>>& speeds,
        const std::vector<QPair<int, double>>& origin,
        int posStart, int posEnd,
        int tStart, int tEnd,
        int maxDev,
        int numSegs,
        std::vector<Segment>& outSegments,
        int minSegmentDurationMs = 60,
        double maxOriginSpeedDiff = 1.25,
        double maxTimeDeviationMs = 30.0,
        QString* p_res_details = nullptr,
        bool enableSecondDerivativeCheck = true)
    {
        outSegments.clear();
        if (numSegs < 1) numSegs = 1;
        if (speeds.empty() || positions.empty()) return false;

        const auto grid = gridBetween(positions, posStart, posEnd, maxDev);

        // Degenerate: only one grid point — the device does not move
        if (grid.size() < 2)
        {
            outSegments.push_back({posEnd, DEVICE_STOP_SPEED, static_cast<double>(tEnd - tStart)});
            return true;
        }

        const int P = static_cast<int>(grid.size());
        const int S = static_cast<int>(speeds.size());
        const int numSteps = numSegs;

        // This function plans MOVES only (no hold / stop sections);
        // hold-zone planning lives in planHalfStrokeDPHoldZones.
        const int totalDurMs = (tEnd > tStart) ? (tEnd - tStart) : 0;

        // mm at each grid point
        std::vector<double> gridMm(P);
        for (int i = 0; i < P; i++)
            gridMm[i] = mmForDevPos(positions, static_cast<double>(grid[i]));

        const double mt = mmTotal(positions, maxDev);

        // -----------------------------------------------------------------
        // Precompute reference SPEED at each step boundary (uniform time grid)
        // refSpeedAtStep[k] = average reference speed during interval [t_{k-1}, t_k]
        // Used by the direction constraint (HARD filter on 2nd derivative).
        // -----------------------------------------------------------------
        std::vector<double> refSpeedAtStep(numSteps + 1);
        refSpeedAtStep[0] = 0.0;
        for (int k = 1; k <= numSteps; k++)
        {
            const int tK  = tStart + static_cast<int>(
                std::round(static_cast<double>(tEnd - tStart) * k / numSteps));
            const int tKm = tStart + static_cast<int>(
                std::round(static_cast<double>(tEnd - tStart) * (k - 1) / numSteps));
            const double mmK  = std::clamp(sampleOriginSecondAt(origin, tK), 0.0, 100.0) / 100.0 * mt;
            const double mmKm = std::clamp(sampleOriginSecondAt(origin, tKm), 0.0, 100.0) / 100.0 * mt;
            const double dtMs = static_cast<double>(tK - tKm);
            refSpeedAtStep[k] = (dtMs > 0.0) ? std::abs(mmK - mmKm) / (dtMs / 1000.0) : 0.0;
        }

        // Max origin speed (mm/s) over [tStart, tEnd] — for capping device speed
        double maxOriginSpeedMmSec = 0.0;
        {
            const int N = origin.size();
            int i, j, strokeIdStart = -1, strokeIdEnd = -1;

            for (i = 0; i < N; i++)
            {
                if (origin[i].first >= tStart) { strokeIdStart = i; break; }
            }
            if (strokeIdStart == -1)
                return false;

            for (i = strokeIdStart + 1; i < N; i++)
            {
                if (origin[i].first >= tEnd) { strokeIdEnd = i; break; }
            }
            if (strokeIdEnd == -1)
                return false;

            for (i = strokeIdStart; i < strokeIdEnd; i++)
            {
                j = i + 1;
                if (origin[j].first - origin[i].first < 50)
                {
                    j++;
                }

                if (j <= strokeIdEnd)
                {
                    double piMm = std::clamp(origin[i].second, 0.0, 100.0) / 100.0 * mt;
                    double pjMm = std::clamp(origin[j].second, 0.0, 100.0) / 100.0 * mt;

                    double v = (std::abs(pjMm - piMm) * 1000.0) / (origin[j].first - origin[i].first);
                    if (v > maxOriginSpeedMmSec) maxOriginSpeedMmSec = v;
                }
            }

            i = strokeIdEnd;
            j = strokeIdEnd;

            if (i > strokeIdStart)
            {
                i--;
                if ((i > strokeIdStart) && (origin[j].first - origin[i].first < 50))
                {
                    i--;
                }

                double piMm = std::clamp(origin[i].second, 0.0, 100.0) / 100.0 * mt;
                double pjMm = std::clamp(origin[j].second, 0.0, 100.0) / 100.0 * mt;

                double v = (std::abs(pjMm - piMm) * 1000.0) / (origin[j].first - origin[i].first);
                if (v > maxOriginSpeedMmSec) maxOriginSpeedMmSec = v;
            }
        }

        // Speeds in mm/s (indexed by speed index)
        std::vector<double> vOfSpeed(S);
        for (int s = 0; s < S; s++)
            vOfSpeed[s] = speeds[s].second;

        int maxSafeSpeed = S - 1;
        const double amplitudeMm = std::abs(gridMm[P - 1] - gridMm[0]);

        // Cap speed by origin's max speed with margin
        if (maxOriginSpeedMmSec > 0.0)
        {
            const double originSpeedCap = std::max(vOfSpeed.front(), maxOriginSpeedMmSec * maxOriginSpeedDiff);
            for (int s = S - 1; s > 0; s--)
            {
                if (vOfSpeed[s] > originSpeedCap)
                    maxSafeSpeed = std::min(maxSafeSpeed, s - 1);
                else
                    break;
            }
        }

        const double totalMsVal = static_cast<double>(tEnd - tStart);

        // Minimum segment duration (this function plans moves only)
        const double minSegMs = (minSegmentDurationMs > 0)
            ? std::min(static_cast<double>(minSegmentDurationMs), totalMsVal)
            : 0.0;

        // =============================================================
        // OPTIMIZATION TOGGLES — set to false to revert to old behavior
        // =============================================================
        constexpr bool OPT_ACTIVE_LISTS = true;  // [1] Iterate only non-empty states
        constexpr bool OPT_INLINE_SEGMS = true;  // [2] distMm*1000/v (no calcSegmentTimeMs)
        constexpr bool OPT_REF_LUT      = true;  // [3] refMmLut[] (no sampleOriginSecondAt)
        constexpr bool OPT_DIR_TABLE    = true;  // [4] Precomputed dirTable (no lambda)
        constexpr bool OPT_TIGHT_PNEXT  = true;  // [5] pNext from pPrev+1 (vs from 0)
        // =============================================================

        // Cost weights
        constexpr double wShape = 1.0;   // multiplier on RMSE (mm)
        constexpr double wTime  = 100.0;  // multiplier on (excess ms)^2

        // Direction constraint tolerance (mm/s)
        constexpr double kDirEps = 0.01;

        // -----------------------------------------------------------------
        // DP without relaxation: each state holds a vector of candidates
        // -----------------------------------------------------------------
        struct Candidate
        {
            double accumTime  = 0.0;
            double shapeSumSq = 0.0;   // accumulated sum of shapeErr^2 over intermediate boundaries
            double srcVelMm   = 0.0;   // mean source velocity (mm/s) over this segment
            int prevPosIdx    = -1;
            int prevSpeed     = -1;
            int prevIdx       = -1;   // index into dp[k-1][prevPosIdx][prevSpeed]
        };

        using StateVec = std::vector<Candidate>;
        std::vector<std::vector<std::vector<StateVec>>> dp(
            numSteps + 1,
            std::vector<std::vector<StateVec>>(
                P,
                std::vector<StateVec>(S)));

        const bool directionUp = (posEnd >= posStart);

        // -----------------------------------------------------------------
        // Precomputed 2nd-derivative direction table:
        // dirTable[k][sPrev][sNext] == 1 means the speed transition is
        // allowed at step k. mode +1: device must not decelerate;
        // mode -1: must not accelerate; mode 0: free.
        // (sNext == sPrev is always allowed: constant speed -> zero
        // 2nd derivative inside the run.)
        // -----------------------------------------------------------------
        std::vector<std::vector<std::vector<unsigned char>>> dirTable(
            numSteps + 1,
            std::vector<std::vector<unsigned char>>(
                S, std::vector<unsigned char>(S, 1)));
        for (int k = 1; k <= numSteps; k++)
        {
            int mode = 0;
            if (k == 1)
            {
                if (refSpeedAtStep[1] > kDirEps) mode = 1;
            }
            else
            {
                const double prevRef = refSpeedAtStep[k - 1];
                const double curRef  = refSpeedAtStep[k];
                if (curRef > prevRef + kDirEps)      mode = 1;
                else if (curRef < prevRef - kDirEps) mode = -1;
            }
            if (mode != 0)
            {
                auto& table = dirTable[k];
                for (int sp = 0; sp <= maxSafeSpeed; sp++)
                    for (int sn = 0; sn <= maxSafeSpeed; sn++)
                        table[sp][sn] = (mode > 0)
                            ? (vOfSpeed[sn] >= vOfSpeed[sp])
                            : (vOfSpeed[sn] <= vOfSpeed[sp]);
            }
        }

        // LUT of the reference position (mm) indexed by absolute-time offset
        // [0 .. totalDurMs]; replaces sampleOriginSecondAt (binary search)
        // in the inner DP loop.
        std::vector<double> refMmLut(totalDurMs + 1);
        for (int i = 0; i <= totalDurMs; i++)
            refMmLut[i] = std::clamp(
                sampleOriginSecondAt(origin, tStart + i), 0.0, 100.0) / 100.0 * mt;

        // Init: step 0, posIdx 0 (grid[0] == posStart), any real speed.
        // activePrev holds packed (posIdx * S + speed) codes of non-empty states.
        std::vector<int> activePrev;
        activePrev.reserve(S);
        for (int s = 0; s <= maxSafeSpeed; s++)
        {
            dp[0][0][s].push_back({0.0, 0.0, 0.0, -1, -1, -1});
            activePrev.push_back(s);
        }


        // -----------------------------------------------------------------
        // Pareto pruning: for a state vector, keep only non-dominated candidates.
        // A dominates B if A.accumTime <= B.accumTime AND A.shapeSumSq <= B.shapeSumSq
        // (at least one strict). Sort by accumTime, keep decreasing shapeSumSq front.
        // -----------------------------------------------------------------
        auto prunePareto = [](StateVec& vec)
        {
            if (vec.size() <= 1) return;
            std::sort(vec.begin(), vec.end(),
                [](const Candidate& a, const Candidate& b)
                {
                    if (a.accumTime != b.accumTime)
                        return a.accumTime < b.accumTime;
                    return a.shapeSumSq < b.shapeSumSq;
                });
            StateVec front;
            front.reserve(vec.size());
            double minShapeSq = std::numeric_limits<double>::infinity();
            for (const auto& c : vec)
            {
                if (c.shapeSumSq < minShapeSq)
                {
                    front.push_back(c);
                    minShapeSq = c.shapeSumSq;
                }
            }
            vec.swap(front);
        };

        // -----------------------------------------------------------------
        // Main DP loop (active states only)
        // -----------------------------------------------------------------
        for (int k = 1; k <= numSteps; k++)
        {
            const bool isLast = (k == numSteps);

            std::vector<int> activeCur;

            if (OPT_ACTIVE_LISTS)
            {
                for (const int code : activePrev)
                {
                    const int pPrev = code / S;
                    const int sPrev = code % S;
                    const StateVec& curList = dp[k - 1][pPrev][sPrev];

                    // [5] pNext bounds: the grid is always ordered from posStart
                    // to posEnd (reversed by gridBetween for backward strokes),
                    // so the device always advances to a strictly higher index.
                    // On the last step we must land exactly on P-1.
                    const int pNextBegin = isLast ? (P - 1)
                        : (OPT_TIGHT_PNEXT ? (pPrev + 1) : 0);
                    const int pNextEnd   = P;

                    const auto& dirRow = dirTable[k][sPrev];

                    for (int pNext = pNextBegin; pNext < pNextEnd; pNext++)
                    {
                        if (pNext == pPrev) continue;

                        // [5] fallback: old-style value monotonicity check
                        if (!OPT_TIGHT_PNEXT)
                        {
                            if (directionUp && grid[pNext] <= grid[pPrev]) continue;
                            if (!directionUp && grid[pNext] >= grid[pPrev]) continue;
                        }

                        const double distMm = std::abs(gridMm[pNext] - gridMm[pPrev]);
                        if (distMm <= 1e-9) continue;

                        for (int sNext = 0; sNext <= maxSafeSpeed; sNext++)
                        {
                            // [2] segMs computation
                            const double segMs = OPT_INLINE_SEGMS
                                ? distMm * 1000.0 / vOfSpeed[sNext]
                                : calcSegmentTimeMs(positions, speeds, grid[pPrev], grid[pNext], sNext);
                            if (minSegMs > 0.0 && segMs < minSegMs) continue;

                            StateVec& dst = dp[k][pNext][sNext];
                            if (dst.empty() && dst.capacity() < 8) dst.reserve(8);

                            for (int curIdx = 0; curIdx < static_cast<int>(curList.size()); curIdx++)
                            {
                                const Candidate& cur = curList[curIdx];
                                const double newAccum = cur.accumTime + segMs;

                                // Mean source velocity over this segment (full interval)
                                const int tA = std::clamp(static_cast<int>(std::round(cur.accumTime)), 0, totalDurMs);
                                const int tB = std::clamp(static_cast<int>(std::round(newAccum)), 0, totalDurMs);
                                const double newSrcVelMm = (tB > tA)
                                    ? (refMmLut[tB] - refMmLut[tA]) / ((tB - tA) / 1000.0)
                                    : cur.srcVelMm;

                                // Direction constraint: compare physical source acceleration with speed change
                                if (enableSecondDerivativeCheck && sNext != sPrev)
                                {
                                    const double srcAccRaw = newSrcVelMm - cur.srcVelMm;
                                    const double srcPhysAcc = directionUp ? srcAccRaw : -srcAccRaw;
                                    if (srcPhysAcc > kDirEps && vOfSpeed[sNext] < vOfSpeed[sPrev]) continue;
                                    if (srcPhysAcc < -kDirEps && vOfSpeed[sNext] > vOfSpeed[sPrev]) continue;
                                }

                                // Shape error is accumulated at INTERMEDIATE
                                // boundaries only (the final boundary is excluded).
                                double newShapeSumSq = cur.shapeSumSq;
                                if (!isLast)
                                {
                                    // [3] refMmLut vs sampleOriginSecondAt
                                    double refMm;
                                    if (OPT_REF_LUT)
                                    {
                                        int rel = static_cast<int>(std::round(newAccum));
                                        if (rel < 0) rel = 0;
                                        else if (rel > totalDurMs) rel = totalDurMs;
                                        refMm = refMmLut[rel];
                                    }
                                    else
                                    {
                                        const int tActual = std::clamp(
                                            tStart + static_cast<int>(std::round(newAccum)),
                                            tStart, tEnd);
                                        const double sRef = sampleOriginSecondAt(origin, tActual);
                                        refMm = std::clamp(sRef, 0.0, 100.0) / 100.0 * mt;
                                    }
                                    const double shapeErr = gridMm[pNext] - refMm;
                                    newShapeSumSq += shapeErr * shapeErr;
                                }

                                dst.push_back({
                                    newAccum, newShapeSumSq, newSrcVelMm, pPrev, sPrev, curIdx
                                });
                            }
                        }
                    }
                }
            }
            else
            {
                // [1] fallback: old-style full P x S iteration
                for (int pPrev = 0; pPrev < P; pPrev++)
                {
                    for (int sPrev = 0; sPrev < S; sPrev++)
                    {
                        const StateVec& curList = dp[k - 1][pPrev][sPrev];
                        if (curList.empty()) continue;

                        const int pNextBegin = isLast ? (P - 1)
                            : (OPT_TIGHT_PNEXT ? (pPrev + 1) : 0);
                        const int pNextEnd   = P;

                        const auto& dirRow = dirTable[k][sPrev];

                        for (int pNext = pNextBegin; pNext < pNextEnd; pNext++)
                        {
                            if (pNext == pPrev) continue;

                            if (!OPT_TIGHT_PNEXT)
                            {
                                if (directionUp && grid[pNext] <= grid[pPrev]) continue;
                                if (!directionUp && grid[pNext] >= grid[pPrev]) continue;
                            }

                            const double distMm = std::abs(gridMm[pNext] - gridMm[pPrev]);
                            if (distMm <= 1e-9) continue;

                            for (int sNext = 0; sNext <= maxSafeSpeed; sNext++)
                            {
                                const double segMs = OPT_INLINE_SEGMS
                                    ? distMm * 1000.0 / vOfSpeed[sNext]
                                    : calcSegmentTimeMs(positions, speeds, grid[pPrev], grid[pNext], sNext);
                                if (minSegMs > 0.0 && segMs < minSegMs) continue;

                                StateVec& dst = dp[k][pNext][sNext];
                                if (dst.empty() && dst.capacity() < 8) dst.reserve(8);

                                for (int curIdx = 0; curIdx < static_cast<int>(curList.size()); curIdx++)
                                {
                                    const Candidate& cur = curList[curIdx];
                                    const double newAccum = cur.accumTime + segMs;

                                    // Mean source velocity over this segment (full interval)
                                    const int tA = std::clamp(static_cast<int>(std::round(cur.accumTime)), 0, totalDurMs);
                                    const int tB = std::clamp(static_cast<int>(std::round(newAccum)), 0, totalDurMs);
                                    const double newSrcVelMm = (tB > tA)
                                        ? (refMmLut[tB] - refMmLut[tA]) / ((tB - tA) / 1000.0)
                                        : cur.srcVelMm;

                                    // Direction constraint: compare physical source acceleration with speed change
                                    if (enableSecondDerivativeCheck && sNext != sPrev)
                                    {
                                        const double srcAccRaw = newSrcVelMm - cur.srcVelMm;
                                        const double srcPhysAcc = directionUp ? srcAccRaw : -srcAccRaw;
                                        if (srcPhysAcc > kDirEps && vOfSpeed[sNext] < vOfSpeed[sPrev]) continue;
                                        if (srcPhysAcc < -kDirEps && vOfSpeed[sNext] > vOfSpeed[sPrev]) continue;
                                    }

                                    double newShapeSumSq = cur.shapeSumSq;
                                    if (!isLast)
                                    {
                                        double refMm;
                                        if (OPT_REF_LUT)
                                        {
                                            int rel = static_cast<int>(std::round(newAccum));
                                            if (rel < 0) rel = 0;
                                            else if (rel > totalDurMs) rel = totalDurMs;
                                            refMm = refMmLut[rel];
                                        }
                                        else
                                        {
                                            const int tActual = std::clamp(
                                                tStart + static_cast<int>(std::round(newAccum)),
                                                tStart, tEnd);
                                            const double sRef = sampleOriginSecondAt(origin, tActual);
                                            refMm = std::clamp(sRef, 0.0, 100.0) / 100.0 * mt;
                                        }
                                        const double shapeErr = gridMm[pNext] - refMm;
                                        newShapeSumSq += shapeErr * shapeErr;
                                    }

                                    dst.push_back({
                                        newAccum, newShapeSumSq, newSrcVelMm, pPrev, sPrev, curIdx
                                    });
                                }
                            }
                        }
                    }
                }
            }

            // Prune all touched states for step k, build the active list.
            activeCur.reserve(P * S);
            for (int p = 0; p < P; p++)
                for (int s = 0; s < S; s++)
                {
                    StateVec& vec = dp[k][p][s];
                    if (vec.empty()) continue;
                    prunePareto(vec);
                    if (!vec.empty()) activeCur.push_back(p * S + s);
                }
            activePrev.swap(activeCur);
        }

        // -----------------------------------------------------------------
        // Select the best final candidate
        // -----------------------------------------------------------------
        double bestFinalCost = std::numeric_limits<double>::infinity();
        int bestFinalS = -1, bestFinalIdx = -1;

        for (int s = 0; s < S; s++)
        {
            const StateVec& finalList = dp[numSteps][P - 1][s];
            for (int idx = 0; idx < static_cast<int>(finalList.size()); idx++)
            {
                const Candidate& cand = finalList[idx];
                const double finalAccum = cand.accumTime;

                // RMSE over intermediate boundaries (numSteps - 1 boundaries)
                double shapeCost = 0.0;
                if (numSteps > 1)
                {
                    const double rmse = std::sqrt(cand.shapeSumSq / (numSteps - 1));
                    shapeCost = wShape * rmse;
                }

                // Threshold time cost
                double timeCost = 0.0;
                const double absDev = std::abs(finalAccum - totalMsVal);
                if (absDev > maxTimeDeviationMs)
                {
                    const double excess = absDev - maxTimeDeviationMs;
                    timeCost = wTime * excess * excess;
                }

                const double finalCost = shapeCost + timeCost;
                if (finalCost < bestFinalCost)
                {
                    bestFinalCost = finalCost;
                    bestFinalS = s;
                    bestFinalIdx = idx;
                }
            }
        }

        if (bestFinalS < 0) return false;

        // -----------------------------------------------------------------
        // Backtrack to recover the optimal chain
        // -----------------------------------------------------------------
        std::vector<Segment> segs(numSteps);
        int curP = P - 1;
        int curS = bestFinalS;
        int curIdx = bestFinalIdx;

        for (int k = numSteps; k >= 1; k--)
        {
            const Candidate& node = dp[k][curP][curS][curIdx];
            const int prevP = node.prevPosIdx;
            const int prevS = node.prevSpeed;

            segs[k - 1].dev_pos   = grid[curP];
            segs[k - 1].dev_speed = curS;
            const double distMm = (prevP >= 0)
                ? std::abs(gridMm[curP] - gridMm[prevP]) : 0.0;
            segs[k - 1].time_ms = (distMm > 1e-9)
                ? distMm * 1000.0 / vOfSpeed[curS] : 0.0;

            curP = prevP;
            curS = prevS;
            curIdx = node.prevIdx;
        }

        outSegments = std::move(segs);

        // =============================================================
        // Diagnostic log: source-curve derivatives vs planned segments
        // (runs after backtrack; O(numSteps) — negligible cost)
        // =============================================================
        if (p_res_details)
        {
            *p_res_details += QString("[DP DIAG] INPUT: posStart=%1 posEnd=%2 tStart=%3 tEnd=%4 maxDev=%5 numSegs=%6 minSegDur=%7 maxOrigSpdDiff=%8 maxTimeDev=%9 enableSecondDerivativeCheck=%10\n")
                .arg(posStart).arg(posEnd)
                .arg(tStart).arg(tEnd)
                .arg(maxDev).arg(numSegs)
                .arg(minSegmentDurationMs)
                .arg(maxOriginSpeedDiff, 0, 'f', 4)
                .arg(maxTimeDeviationMs, 0, 'f', 4)
                .arg(enableSecondDerivativeCheck);

            // Dump all origin points: {t: posFun:}
            {
                QString pts;
                for (const auto& p : origin)
                    pts += QString("{t:%1 funPos:%2} ").arg(p.first).arg(100.0 - p.second, 0, 'f', 1);
                *p_res_details += QString("[DP DIAG] ORIGIN(%1 points): %2\n").arg(origin.size()).arg(pts);
            }

            auto fmtTime = [](int tMs) -> QString {
                const int h  = tMs / 3600000;
                const int m  = (tMs / 60000) % 60;
                const int s  = (tMs / 1000) % 60;
                const int ms = tMs % 1000;
                return QString("%1:%2:%3:%4")
                    .arg(h)
                    .arg(m, 2, 10, QChar('0'))
                    .arg(s, 2, 10, QChar('0'))
                    .arg(ms, 3, 10, QChar('0'));
            };

            // Cumulative time at each segment boundary
            std::vector<int> segT(numSteps + 1);
            segT[0] = tStart;
            for (int i = 0; i < numSteps; i++)
                segT[i + 1] = segT[i] + static_cast<int>(std::round(outSegments[i].time_ms));

            // Source funscript position (0..100) at each boundary
            std::vector<double> srcPos(numSteps + 1);
            for (int i = 0; i <= numSteps; i++)
                srcPos[i] = sampleOriginSecondAt(origin, segT[i]);

            // Average source velocity (funscript units/s) per segment interval
            std::vector<double> srcVelAvg(numSteps);
            for (int i = 0; i < numSteps; i++)
            {
                const double dur = static_cast<double>(segT[i + 1] - segT[i]);
                srcVelAvg[i] = (dur > 1e-6)
                    ? (srcPos[i + 1] - srcPos[i]) / (dur / 1000.0)
                    : 0.0;
            }

            for (int i = 0; i < numSteps; i++)
            {
                const int startDevPos = (i == 0) ? posStart : outSegments[i - 1].dev_pos;
                const double velStart = srcVelAvg[(i > 0) ? (i - 1) : i];
                const double velEnd   = srcVelAvg[i];
                const double durSec   = static_cast<double>(segT[i + 1] - segT[i]) / 1000.0;
                const double velAcc   = (durSec > 1e-6) ? (velEnd - velStart) / durSec : 0.0;
                // Annotation: source interval used for velStart
                const int vs = (i > 0) ? (i - 1) : i;
                const QString vsAnn = QString("{srcT=[%1..%2] srcFunPos=[%3..%4]}")
                    .arg(fmtTime(segT[vs])).arg(fmtTime(segT[vs + 1]))
                    .arg(100 - srcPos[vs], 0, 'f', 1).arg(100 - srcPos[vs + 1], 0, 'f', 1);

                // Annotation: source interval used for velEnd
                const QString veAnn = QString("{srcT=[%1..%2] srcFunPos=[%3..%4]}")
                    .arg(fmtTime(segT[i])).arg(fmtTime(segT[i + 1]))
                    .arg(100 - srcPos[i], 0, 'f', 1).arg(100 - srcPos[i + 1], 0, 'f', 1);

                const double startFunPos = 100.0 - secondForDevPos(positions, static_cast<double>(startDevPos), maxDev);
                const double endFunPos   = 100.0 - secondForDevPos(positions, static_cast<double>(outSegments[i].dev_pos), maxDev);

                const QString line =
                    QString("[DP DIAG] seg %1/%2: t=[%3..%4] dur=%5ms dev_pos=[%6..%7] funPos=[%8..%9] dev_speed=%10 ")
                        .arg(i).arg(numSteps)
                        .arg(fmtTime(segT[i])).arg(fmtTime(segT[i + 1]))
                        .arg(static_cast<int>(outSegments[i].time_ms))
                        .arg(startDevPos).arg(outSegments[i].dev_pos)
                        .arg(startFunPos, 0, 'f', 1).arg(endFunPos, 0, 'f', 1)
                        .arg(outSegments[i].dev_speed)
                    + QString("srcVel=[%1%2 %3..%4%5 %6] srcVelAcc=%7")
                        .arg(velStart >= 0 ? "+" : "").arg(velStart, 0, 'f', 3).arg(vsAnn)
                        .arg(velEnd >= 0 ? "+" : "").arg(velEnd, 0, 'f', 3).arg(veAnn)
                        .arg(velAcc, 0, 'f', 4);

                *p_res_details += line + "\n";
            }

            // PER-SEGMENT VERDICT: if dev_speed changes, direction must match srcVelAcc direction
            if (enableSecondDerivativeCheck)
            {
                int firstMismatchSeg = -1;
                for (int i = 1; i < numSteps; i++)
                {
                    const int prevSpd = outSegments[i - 1].dev_speed;
                    const int curSpd  = outSegments[i].dev_speed;
                    if (curSpd == prevSpd) continue; // no speed change — always allowed

                    // Source physical acceleration direction for this segment
                    const double srcAccRaw = srcVelAvg[i] - srcVelAvg[i - 1];
                    const double srcPhysAcc = directionUp ? srcAccRaw : -srcAccRaw;
                    if (std::abs(srcPhysAcc) < 1e-9) continue; // source flat — no constraint

                    const bool srcAccel = (srcPhysAcc > 0);
                    const bool resAccel = (curSpd > prevSpd);
                    if (srcAccel != resAccel)
                    {
                        firstMismatchSeg = i;
                        break;
                    }
                }

                if (firstMismatchSeg >= 0)
                {
                    const int i = firstMismatchSeg;
                    const double srcAccRaw = srcVelAvg[i] - srcVelAvg[i - 1];
                    const double srcPhysAcc = directionUp ? srcAccRaw : -srcAccRaw;
                    *p_res_details +=
                        QString("[DP DIAG] VERDICT: FIRST MISMATCH at seg %1/%2 "
                                "(dev_speed %3->%4, srcPhysAcc=%5%6)\n")
                            .arg(i).arg(numSteps)
                            .arg(outSegments[i - 1].dev_speed)
                            .arg(outSegments[i].dev_speed)
                            .arg(srcPhysAcc >= 0 ? "+" : "")
                            .arg(srcPhysAcc, 0, 'f', 2);
                }
                else
                {
                    *p_res_details +=
                        "[DP DIAG] VERDICT: MATCH (all speed-change directions align with srcVelAcc)\n";
                }
            }
        }

        return true;
    }

    // -----------------------------------------------------------------

    inline int getMaxSegs(int maxSegs, int posStart, int posEnd, int tStart, int tEnd, int minSegmentDurationMs)
    {
        int realMaxSegs = std::min( { std::abs(posEnd - posStart) / 10, (tEnd - tStart) / minSegmentDurationMs, maxSegs } );
        return realMaxSegs;
    }

    // -----------------------------------------------------------------

    inline bool getBestHalfStrokeDP(
        const std::vector<QPair<int, double>>& positions,
        const std::vector<QPair<int, double>>& speeds,
        const std::vector<QPair<int, double>>& origin,
        int posStart, int posEnd,
        int tStart, int tEnd,
        int maxDev,
        int maxSegs,
        std::vector<Segment>& outSegments,
        int minSegmentDurationMs,
        double maxOriginSpeedDiff,
        double maxPlannedTimeDeviationMs,
        double maxNormResultTimeDeviationMs)
    {
        double bestAccum = 0.0;
        int bestDev = INT_MAX;
        int realMaxSegs = getMaxSegs(maxSegs, posStart, posEnd, tStart, tEnd, minSegmentDurationMs);

        outSegments.clear();
        if (realMaxSegs < 1)
            return false;

        std::vector<QPair<int, double>> origin_upd;
        origin_upd.reserve(origin.size() + 2);

        {
            const int N = origin.size();
            int i, j, strokeIdStart = -1, strokeIdEnd = -1;

            for (i = 0; i < N; i++)
            {
                if (origin[i].first >= tStart) { strokeIdStart = i; break; }
            }
            if (strokeIdStart == -1)
                return false;

            for (i = strokeIdStart; i < N; i++)
            {
                if (origin[i].first >= tEnd) { strokeIdEnd = i; break; }
            }
            if (strokeIdEnd == -1)
                return false;

            origin_upd.insert(origin_upd.end(), origin.begin(), origin.begin() + strokeIdStart);
            if (origin[strokeIdStart].first != tStart)
            {
                double pos = std::clamp(sampleOriginSecondAt(origin, tStart), 0.0, 100.0);
                origin_upd.emplace_back(tStart, pos);
            }
            if (strokeIdStart < strokeIdEnd)
            {
                origin_upd.insert(origin_upd.end(), origin.begin() + strokeIdStart, origin.begin() + strokeIdEnd);
            }
            if (origin[strokeIdEnd].first != tEnd)
            {
                double pos = std::clamp(sampleOriginSecondAt(origin, tEnd), 0.0, 100.0);
                origin_upd.emplace_back(tEnd, pos);
            }
            origin_upd.insert(origin_upd.end(), origin.begin() + strokeIdEnd, origin.end());
        }

        for (int numSegs = realMaxSegs; numSegs >= 1; numSegs--)
        {
            std::vector<Segment> cand;
            QString res_details;
            if (!planHalfStrokeDP(positions, speeds, origin_upd, posStart, posEnd,
                tStart, tEnd, maxDev, numSegs, cand,
                minSegmentDurationMs, maxOriginSpeedDiff, maxPlannedTimeDeviationMs))
                continue;
            if (cand.empty())
                continue;

            double acc = 0.0;
            for (const auto& seg : cand) acc += seg.time_ms;
            const int dev = std::abs((int)acc - (tEnd - tStart));
            if (dev < bestDev)
            {
                bestDev = dev;
                bestAccum = acc;
                outSegments = cand;
            }
            if (bestDev <= maxNormResultTimeDeviationMs)
                break; // good enough
        }

        if (outSegments.size() == 0)
            return false;

        return true;
    }

    // -----------------------------------------------------------------
    // DP (Viterbi / Bellman) for one half-stroke
    // -----------------------------------------------------------------
    // Plans a sequence of numSegs segments that move the device from
    // posStart to posEnd in the time window [tStart, tEnd], approximating
    // the shape encoded in `origin`.
    //
    // posStart, posEnd: device positions (grid values)
    // tStart, tEnd:     video time (ms) of the stroke's start and end
    // maxDev:           user-configured maximum device position (g_max_device_pos)
    // numSegs:          number of segments (>= 1)
    // minPlateauMs:     minimum duration (ms) of a hold (stop) section.
    //                   Hold variants are stepped in 50 ms increments from
    //                   minPlateauMs up to the full stroke duration.
    //
    // outSegments may contain horizontal "hold" segments with
    // dev_speed == DEVICE_STOP_SPEED (the device stops and holds its
    // position for the segment duration). If the stroke is shorter than
    // minPlateauMs, holds are not possible and the DP behaves exactly as
    // before. A hold as the FINAL segment is penalized when the reference
    // is still moving at the end of the stroke (end speed >= 2/3 of the
    // device's zero speed), so the device does not "park" early at the
    // end position; if the reference is (nearly) stopped, a final hold is
    // allowed without penalty.
    //
    // Returns true if a valid chain was found; outSegments is filled with
    // the optimal sequence.
    inline bool planHalfStrokeDPHoldZones(
        const std::vector<QPair<int, double>>& positions,
        const std::vector<QPair<int, double>>& speeds,
        const std::vector<QPair<int, double>>& origin,
        int posStart, int posEnd,
        int tStart, int tEnd,
        int maxDev,
        int minPlateauMs,
        std::vector<Segment>& outSegments,
        int maxMoveSegsBetweenHolds = 4,
        int minMoveSegsMs = 250,
        int minSegmentDurationMs = 60,
        double maxOriginSpeedDiff = 1.25,
        double maxPlannedTimeDeviationMs = 10.0,
        double maxNormResultTimeDeviationMs = 30.0)
    {

        // temporal
        /*if (tStart == 2220442)
        {
            tStart = tStart;
        }*/

        outSegments.clear();
        if (speeds.empty() || positions.empty()) return false;

        const int totalDurMs = (tEnd > tStart) ? (tEnd - tStart) : 0;
        if (totalDurMs <= 0) return false;

        const double mt = mmTotal(positions, maxDev);
        if (mt <= 1e-6) return false;

        if (posStart == posEnd)
            return false;

        // If the window cannot fit a move + a hold + a move, fall back to a
        // plain DP plan (no hold zone).
        if (totalDurMs < (minPlateauMs + minMoveSegsMs))
        {
            return getBestHalfStrokeDP(positions, speeds, origin, posStart, posEnd,
                tStart, tEnd, maxDev, maxMoveSegsBetweenHolds, outSegments,
                minSegmentDurationMs, maxOriginSpeedDiff, maxPlannedTimeDeviationMs,
                maxNormResultTimeDeviationMs);
        }

        // Minimum device speed (mm/s) — the slowest available speed index. The
        // device cannot move slower than this, so a reference plateau below it
        // is effectively emulated as a hold.
        const double minDeviceSpeed = speeds.front().second;

        // ------------------------------------------------------------------
        // Step 1: search for a hold zone (plateau) starting from tStart in
        // 10 ms steps. We look for the first interval of length minPlateauMs
        // whose average reference speed is below the minimum device speed.
        // If no such interval exists, we fall back to the interval with the
        // lowest average reference speed over the whole window.
        // ------------------------------------------------------------------
        int holdT = -1, minAvgSpeedT = -1;
        int holdEnd = -1;
        int holdDev;
        double minAvgSpeed = DBL_MAX;

        for (int t = tStart; t + minPlateauMs <= tEnd; t += 10)
        {
            const double mm1 = std::clamp(sampleOriginSecondAt(origin, t), 0.0, 100.0) / 100.0 * mt;
            const double mm2 = std::clamp(sampleOriginSecondAt(origin, t + minPlateauMs), 0.0, 100.0) / 100.0 * mt;
            const double dtS = static_cast<double>(minPlateauMs) / 1000.0;
            const double avgSpeed = (dtS > 1e-6) ? std::abs(mm2 - mm1) / dtS : 0.0;

            if (avgSpeed < minAvgSpeed)
            {
                minAvgSpeed = avgSpeed;
                minAvgSpeedT = t;
            }

            if (avgSpeed < minDeviceSpeed)
            {
                holdT = t;
                break;
            }
        }

        if (holdT < 0)
            holdT = minAvgSpeedT;

        if (holdT < 0)
            return false;   // could not find any candidate interval

        if (holdT + minPlateauMs + minMoveSegsMs > tEnd)
        {
            int diff = holdT + minPlateauMs + minMoveSegsMs - tEnd;
            if (diff >= minMoveSegsMs / 2)
            {
                holdT = tEnd - minPlateauMs;
            }
            else
            {
                if (holdT - tStart >= minMoveSegsMs + diff)
                {
                    holdT -= diff;
                }
                else
                {
                    holdT = tEnd - minPlateauMs;
                }
            }
        }

        if (holdT - tStart < minMoveSegsMs)
            holdT = tStart + minMoveSegsMs;

        holdEnd = holdT + minPlateauMs;

        // ------------------------------------------------------------------
        // Step 2: build the left move + hold zone.
        //
        // ------------------------------------------------------------------
        {
            std::vector<Segment> leftSegs;
            double holdDurationMs;
            int v1 = devPosForSecond(positions, sampleOriginSecondAt(origin, holdT), maxDev);
            int v2 = devPosForSecond(positions, sampleOriginSecondAt(origin, holdEnd), maxDev);
            holdDev = (v1 + v2) / 2;
            holdDev -= holdDev % 10;

            const int dirSign = (posEnd >= posStart) ? 1 : -1;

            if (holdDev == posStart)
            {
                holdDev = std::clamp(posStart + dirSign * 10, 0, maxDev);
            }

            if (holdDev == posEnd)
                holdEnd = tEnd;

            //const double startMm = mmForDevPos(positions, static_cast<double>(posStart));
            const double holdMm = mmForDevPos(positions, static_cast<double>(holdDev));
            const double holdSecond = std::clamp(holdMm / mt * 100.0, 0.0, 100.0);

            // Find the absolute time when the origin curve reaches the hold zone
            int tReachAbs = -1;
            for (int t = tStart; t <= tEnd; t += 10)
            {
                const double s = sampleOriginSecondAt(origin, t);
                if (dirSign > 0)
                {
                    if (s >= holdSecond) { tReachAbs = t; break; }
                }
                else
                {
                    if (s <= holdSecond) { tReachAbs = t; break; }
                }
            }

            if (tReachAbs < 0)
                tReachAbs = tEnd;

            if (tReachAbs > holdEnd)
                holdEnd = tReachAbs;

            if (holdEnd + minMoveSegsMs > tEnd)
            {
                int diff = holdEnd + minMoveSegsMs - tEnd;
                if (diff >= minMoveSegsMs / 2)
                {
                    holdEnd = tEnd;
                    holdDev = posEnd;
                }
                else
                {
                    holdEnd -= diff;
                }
            }

            if (!getBestHalfStrokeDP(positions, speeds, origin, posStart, holdDev,
                tStart, holdT, maxDev, maxMoveSegsBetweenHolds, leftSegs,
                minSegmentDurationMs, maxOriginSpeedDiff, maxPlannedTimeDeviationMs,
                maxNormResultTimeDeviationMs))
                return false;

            double leftAccum = 0.0;
            for (const auto& s : leftSegs) leftAccum += s.time_ms;

            holdT = tStart + static_cast<int>(std::lround(leftAccum));

            if (holdEnd - holdT < minPlateauMs)
            {
                int diff = minPlateauMs - (holdEnd - holdT);
                if (holdEnd + minMoveSegsMs <= tEnd - diff)
                {
                    holdEnd += diff;
                }
                else
                {
                    // holdEnd cannot be extended further; accelerate leftSegs
                    // (cyclically from the last segment) to pull holdT earlier,
                    // then re-check the plateau condition each iteration.
                    const int maxSpeedIdx = static_cast<int>(speeds.size()) - 1;
                    int segIdx = static_cast<int>(leftSegs.size()) - 1;

                    while (holdEnd - holdT < minPlateauMs)
                    {
                        // Find the next segment (cyclic, from the end) whose
                        // speed can still be increased.
                        bool accelerated = false;
                        for (int i = 0; i < static_cast<int>(leftSegs.size()); ++i)
                        {
                            if (leftSegs[segIdx].dev_speed < maxSpeedIdx)
                            {
                                int newS = leftSegs[segIdx].dev_speed + 1;
                                leftSegs[segIdx].dev_speed = newS;

                                // Full recalculation of time_ms via real mm distance
                                int startPos = (segIdx == 0)
                                    ? posStart
                                    : leftSegs[segIdx - 1].dev_pos;
                                const double distMm = std::abs(
                                    mmForDevPos(positions, static_cast<double>(leftSegs[segIdx].dev_pos)) -
                                    mmForDevPos(positions, static_cast<double>(startPos)));
                                leftSegs[segIdx].time_ms =
                                    distMm * 1000.0 / speeds[newS].second;

                                accelerated = true;
                                break;
                            }
                            segIdx = (segIdx - 1 + static_cast<int>(leftSegs.size()))
                                     % static_cast<int>(leftSegs.size());
                        }

                        if (!accelerated)
                            break; // all segments are at max speed

                        // Recalculate holdT from the updated segment durations
                        double newLeftAccum = 0.0;
                        for (const auto& s : leftSegs) newLeftAccum += s.time_ms;
                        holdT = tStart + static_cast<int>(std::lround(newLeftAccum));

                        // Re-check: can we now extend holdEnd?
                        if (holdEnd - holdT < minPlateauMs)
                        {
                            diff = minPlateauMs - (holdEnd - holdT);
                            if (holdEnd + minMoveSegsMs <= tEnd - diff)
                                holdEnd += diff;
                        }
                    }
                }
            }

            holdDurationMs = static_cast<double>(holdEnd - holdT);

            outSegments.insert(outSegments.end(), leftSegs.begin(), leftSegs.end());
            outSegments.push_back({ holdDev, DEVICE_STOP_SPEED, holdDurationMs });
        }

        // ------------------------------------------------------------------
        // Step 3: plan the RIGHT move section [holdEnd, tEnd] with the DP.
        // Step 4: if the right section's time deviation exceeds
        // maxNormResultTimeDeviationMs, re-plan the right portion using the
        // full hold-zone algorithm starting from the right edge of the hold.
        // ------------------------------------------------------------------
        if (tEnd > holdEnd)
        {
            bool holdZoneRequired = false;
            {
                const double minSpeedMmS = speeds.front().second;
                const double distMm = std::abs(
                    mmForDevPos(positions, static_cast<double>(posEnd)) -
                    mmForDevPos(positions, static_cast<double>(holdDev)));
                const double minAvailableTimeS = (double)(tEnd - holdEnd - maxNormResultTimeDeviationMs) / 1000.0;
                const double minReachMm = minSpeedMmS * minAvailableTimeS;

                if (distMm < minReachMm)
                {
                    holdZoneRequired = true;
                }
            }

            if (!holdZoneRequired)
            {
                std::vector<Segment> rightSegs;
                double bestAccum = 0.0;
                int bestDev = INT_MAX;

                if (!getBestHalfStrokeDP(positions, speeds, origin, holdDev, posEnd,
                    holdEnd, tEnd, maxDev, maxMoveSegsBetweenHolds, rightSegs,
                    minSegmentDurationMs, maxOriginSpeedDiff, maxPlannedTimeDeviationMs,
                    maxNormResultTimeDeviationMs))
                    holdZoneRequired = true;

                if (!holdZoneRequired)
                {
                    double rightAccum = 0.0;
                    for (const auto& s : rightSegs) rightAccum += s.time_ms;
                    bestDev = std::abs((int)rightAccum - (tEnd - holdEnd));
                    if ((bestDev <= maxNormResultTimeDeviationMs) || (tEnd - holdEnd < minPlateauMs + minMoveSegsMs))
                    {
                        outSegments.insert(outSegments.end(), rightSegs.begin(), rightSegs.end());
                    }
                    else
                    {
                        holdZoneRequired = true;
                    }
                }
            }

            if (holdZoneRequired)
            {
                std::vector<Segment> recSegs;
                if (!planHalfStrokeDPHoldZones(positions, speeds, origin,
                    holdDev, posEnd, holdEnd, tEnd, maxDev, minPlateauMs, recSegs,
                    maxMoveSegsBetweenHolds, minMoveSegsMs, minSegmentDurationMs,
                    maxOriginSpeedDiff, maxPlannedTimeDeviationMs, maxNormResultTimeDeviationMs))
                    return false;
                outSegments.insert(outSegments.end(), recSegs.begin(), recSegs.end());
            }
        }

        return true;
    }
} // namespace FredorchSplinePlanner

// Restore the windows.h min/max macros that were undef'd above, so that
// code after this include can use bare min()/max() calls again.
#ifdef FSP_PLANNER_RESTORE_MAX
#define max(a,b) (((a) > (b)) ? (a) : (b))
#undef FSP_PLANNER_RESTORE_MAX
#endif
#ifdef FSP_PLANNER_RESTORE_MIN
#define min(a,b) (((a) < (b)) ? (a) : (b))
#undef FSP_PLANNER_RESTORE_MIN
#endif
