// Copyright (c) 2026 Tiltshift contributors (MIT License)
// Ported and adapted for Endure / ImmersiveMap (2026).
// SPDX-License-Identifier: MIT
// Reference: https://github.com/tiltshift-maps/tiltshift/blob/main/src/tiles/pace.ts

import Foundation

/// Adaptive download concurrency controller (`2...24` concurrent transfers)
/// learned from observed transfer durations and payload sizes.
public struct TilePace: Sendable {
    public static let minWindow = 2
    public static let maxWindow = 24
    public static let initialWindow = 3

    public private(set) var window: Int
    private var sinceMs: Double = 0
    private var smallBytes: Int = 0

    public init(initialWindow: Int = TilePace.initialWindow) {
        self.window = min(max(initialWindow, Self.minWindow), Self.maxWindow)
    }

    /// True when the link has enough headroom (`window >= 6`) to spend extra
    /// slots on speculative/around prefetching while keeping visible tiles fast.
    public var isRoomy: Bool {
        window >= 6
    }

    public mutating func arrived(durationMs: Double,
                                 bytes: Int,
                                 nowMs: Double,
                                 isModel: Bool = false,
                                 fromCache: Bool = false) {
        if fromCache || durationMs < 20.0 {
            return
        }
        let due = 120.0 + Double(bytes) / 200.0
        if durationMs > 2.0 * due {
            stalled()
        } else if isModel && bytes < 12_000 && durationMs >= 20.0 && durationMs <= 80.0 && window < 16 {
            if sinceMs == 0.0 || nowMs - sinceMs > 120.0 {
                sinceMs = nowMs - durationMs
                smallBytes = 0
            }
            sinceMs = min(sinceMs, nowMs - durationMs)
            smallBytes += bytes
            if smallBytes >= 40_000 {
                window = min(max(window, 6) + 4, 16)
                smallBytes = 0
            }
        } else if bytes >= 12_000 {
            let quick = durationMs <= 80.0 + Double(bytes) / 400.0
            if window >= 8 {
                if quick {
                    window = min(window + 2, Self.maxWindow)
                } else {
                    window = max(window - 2, 8)
                }
            } else if durationMs <= due {
                window += 1
            }
        }
    }

    public mutating func stalled() {
        smallBytes = 0
        window = max(window >> 1, Self.minWindow)
    }

    public mutating func seed(durationMs: Double, bytes: Int, fromCache: Bool = false) {
        if fromCache || bytes < 30_000 {
            return
        }
        if Double(bytes) / max(durationMs, 1.0) > 400.0 {
            window = max(window, 6)
        }
    }
}
