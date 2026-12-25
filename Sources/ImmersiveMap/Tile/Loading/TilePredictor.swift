// Copyright (c) 2026 Tiltshift contributors (MIT License)
// Ported and adapted for Endure / ImmersiveMap (2026).
// SPDX-License-Identifier: MIT
// Reference: https://github.com/tiltshift-maps/tiltshift/blob/main/src/tiles/predictor.ts

import Foundation
import simd

/// Snapshot of camera pose used for request-only predictive tile prefetching.
/// The drawn camera is never modified by prediction.
public struct TilePredictorCamera: Equatable, Sendable {
    public var centerMercator: SIMD2<Double>
    public var zoom: Double
    public var bearing: Double
    public var pitch: Double
    public var width: Double
    public var height: Double

    public init(centerMercator: SIMD2<Double>,
                zoom: Double,
                bearing: Double,
                pitch: Double,
                width: Double,
                height: Double) {
        self.centerMercator = centerMercator
        self.zoom = zoom
        self.bearing = bearing
        self.pitch = pitch
        self.width = width
        self.height = height
    }

    private static let earthCircumferenceM: Double = 40_075_016.685_578_49
    private static let equatorMppZ0: Double = 156_543.033_928_040_97

    public var latitudeRad: Double {
        let y = min(max(centerMercator.y, 0.0), 1.0)
        let n = Double.pi * (1.0 - 2.0 * y)
        return atan(sinh(n))
    }

    public var metersPerPixel: Double {
        let cosLat = max(cos(latitudeRad), 0.01)
        return (Self.equatorMppZ0 * cosLat) / pow(2.0, min(max(zoom, 0.0), 24.0))
    }

    public var metersPerWorldUnit: Double {
        Self.earthCircumferenceM * max(cos(latitudeRad), 0.01)
    }
}

/// Smooths camera velocity across gesture frames and projects a lead camera
/// up to 185 ms ahead for request-only tile prefetching.
public final class TilePredictor {
    private var last: TilePredictorCamera?
    private var stampMs: Double = 0
    private var vDx: Double = 0
    private var vDy: Double = 0
    private var vDz: Double = 0
    private var vDa: Double = 0
    private var vDp: Double = 0
    public private(set) var speed: Double = 0

    public init() {}

    public func reset() {
        last = nil
        stampMs = 0
        vDx = 0
        vDy = 0
        vDz = 0
        vDa = 0
        vDp = 0
        speed = 0
    }

    public func lead(camera: TilePredictorCamera,
                     moving: Bool,
                     nowMs: Double,
                     reach: Double = 1.0) -> TilePredictorCamera? {
        let previous = last
        let dt = nowMs - stampMs
        last = camera
        stampMs = nowMs

        guard let prev = previous, moving, dt > 0.0, dt <= 170.0 else {
            vDx = 0
            vDy = 0
            vDz = 0
            vDa = 0
            vDp = 0
            speed = 0
            return nil
        }

        let mPerWorld = camera.metersPerWorldUnit
        var rawDx = camera.centerMercator.x - prev.centerMercator.x
        if rawDx > 0.5 { rawDx -= 1.0 }
        else if rawDx < -0.5 { rawDx += 1.0 }
        let rawDy = camera.centerMercator.y - prev.centerMercator.y

        let nextDx = rawDx * mPerWorld
        let nextDy = rawDy * mPerWorld
        let nextDz = camera.zoom - prev.zoom
        let nextDa = Self.wrapAngleRad(camera.bearing - prev.bearing)
        let nextDp = camera.pitch - prev.pitch

        let t = 1.0 - exp(-dt / 42.0)
        let invDt = 1.0 / max(dt, 5.0)
        vDx += (nextDx * invDt - vDx) * t
        vDy += (nextDy * invDt - vDy) * t
        vDz += (nextDz * invDt - vDz) * t
        vDa += (nextDa * invDt - vDa) * t
        vDp += (nextDp * invDt - vDp) * t

        let mpp = max(camera.metersPerPixel, 1e-6)
        let daDeg = vDa * 180.0 / Double.pi
        let dpDeg = vDp * 180.0 / Double.pi
        let s2 = pow(vDx / mpp, 2.0)
            + pow(vDy / mpp, 2.0)
            + pow(vDz * 410.0, 2.0)
            + pow(daDeg * 5.0, 2.0)
            + pow(dpDeg * 4.0, 2.0)
        speed = sqrt(s2)

        guard speed >= 0.17 else {
            return nil
        }

        let minDim = max(min(camera.width, camera.height), 1.0)
        let horizon = min(185.0, max(154.0, minDim * 0.85) / speed)
        let panScale = (horizon * reach) / mPerWorld

        var nx = (camera.centerMercator.x + vDx * panScale).truncatingRemainder(dividingBy: 1.0)
        if nx < 0.0 { nx += 1.0 }
        let ny = min(max(camera.centerMercator.y + vDy * panScale, 0.0001), 0.9999)
        let nextZoom = min(max(camera.zoom + vDz * horizon, 0.0), 22.0)
        let nextBearing = camera.bearing + vDa * horizon
        let nextPitch = min(max(camera.pitch + vDp * horizon, 0.0), 85.0 * Double.pi / 180.0)

        return TilePredictorCamera(
            centerMercator: SIMD2<Double>(nx, ny),
            zoom: nextZoom,
            bearing: nextBearing,
            pitch: nextPitch,
            width: camera.width,
            height: camera.height
        )
    }

    private static func wrapAngleRad(_ delta: Double) -> Double {
        var d = delta
        while d > Double.pi { d -= 2.0 * Double.pi }
        while d < -Double.pi { d += 2.0 * Double.pi }
        return d
    }
}
