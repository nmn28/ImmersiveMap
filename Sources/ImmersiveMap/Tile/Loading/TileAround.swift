// Copyright (c) 2026 Tiltshift contributors (MIT License)
// Ported and adapted for Endure / ImmersiveMap (2026).
// SPDX-License-Identifier: MIT
// Reference: https://github.com/tiltshift-maps/tiltshift/blob/main/src/tiles/around.ts

import Foundation
import Network
import simd

/// Tracks iOS/macOS Low Data Mode (`NWPath.isConstrained`) so speculative
/// around-tile preloading pauses automatically while visible tiles stay unaffected.
public final class TileLowDataMonitor: @unchecked Sendable {
    public static let shared = TileLowDataMonitor()

    private let lock = NSLock()
    private var _isConstrained: Bool = false
    private let monitor: NWPathMonitor
    private let queue = DispatchQueue(label: "io.endure.tile.lowdata", qos: .utility)

    private init() {
        let monitor = NWPathMonitor()
        self.monitor = monitor
        monitor.pathUpdateHandler = { [weak self] path in
            guard let self else { return }
            self.lock.lock()
            self._isConstrained = path.isConstrained
            self.lock.unlock()
        }
        monitor.start(queue: queue)
    }

    public var isConstrained: Bool {
        lock.lock()
        defer { lock.unlock() }
        return _isConstrained
    }
}

/// Computes surrounding prefetch tiles (~0.7 screens around the current camera
/// at rest, or around a predicted lead camera during motion), excluding visible
/// tiles and sorting nearest-first.
public enum TileAround {
    public struct TileCoord: Hashable, Sendable {
        public let z: Int
        public let x: Int
        public let y: Int

        public init(z: Int, x: Int, y: Int) {
            self.z = z
            self.x = x
            self.y = y
        }
    }

    public static func aroundCenters(camera: TilePredictorCamera) -> [SIMD2<Double>] {
        let mpp = camera.metersPerPixel
        let mPerWorld = max(camera.metersPerWorldUnit, 1.0)
        let across = (camera.width * mpp * 0.7) / mPerWorld
        let along = (camera.height * mpp * 0.7) / mPerWorld
        let rx = cos(camera.bearing)
        let ry = sin(camera.bearing)
        let dirs: [(Double, Double)] = [(0, 1), (1, 0), (-1, 0), (0, -1)]
        return dirs.map { (a, b) in
            let dx = rx * across * a - ry * along * b
            let dy = ry * across * a + rx * along * b
            var nx = (camera.centerMercator.x + dx).truncatingRemainder(dividingBy: 1.0)
            if nx < 0.0 { nx += 1.0 }
            let ny = min(max(camera.centerMercator.y + dy, 0.0001), 0.9999)
            return SIMD2<Double>(nx, ny)
        }
    }

    public static func aroundTiles(visible: Set<TileCoord>,
                                   camera: TilePredictorCamera,
                                   zoom: Int,
                                   maxTiles: Int = 24) -> [TileCoord] {
        guard maxTiles > 0 else { return [] }
        var seen = visible
        var found: [TileCoord] = []
        for center in aroundCenters(camera: camera) {
            collectViewportTiles(center: center, camera: camera, zoom: zoom, halfScale: 0.55, out: &found, seen: &seen)
        }
        found.sort { tileDistSq($0, center: camera.centerMercator) < tileDistSq($1, center: camera.centerMercator) }
        if found.count > maxTiles {
            found.removeSubrange(maxTiles...)
        }
        return found
    }

    public static func predictedTiles(visible: Set<TileCoord>,
                                      lead: TilePredictorCamera,
                                      zoom: Int,
                                      maxTiles: Int = 24) -> [TileCoord] {
        guard maxTiles > 0 else { return [] }
        var seen = visible
        var found: [TileCoord] = []
        collectViewportTiles(center: lead.centerMercator, camera: lead, zoom: zoom, halfScale: 0.75, out: &found, seen: &seen)
        found.sort { tileDistSq($0, center: lead.centerMercator) < tileDistSq($1, center: lead.centerMercator) }
        if found.count > maxTiles {
            found.removeSubrange(maxTiles...)
        }
        return found
    }

    private static func collectViewportTiles(center: SIMD2<Double>,
                                             camera: TilePredictorCamera,
                                             zoom: Int,
                                             halfScale: Double,
                                             out: inout [TileCoord],
                                             seen: inout Set<TileCoord>) {
        let z = min(max(zoom, 0), 22)
        let count = 1 << z
        let countD = Double(count)
        let mpp = camera.metersPerPixel
        let mPerWorld = max(camera.metersPerWorldUnit, 1.0)
        let halfSpanW = (hypot(camera.width, camera.height) * 0.5 * halfScale * mpp) / mPerWorld
        let halfTiles = min(max(halfSpanW * countD, 0.5), 4.0)

        let cx = center.x * countD
        let cy = center.y * countD
        let x0 = Int(floor(cx - halfTiles))
        let x1 = Int(floor(cx + halfTiles))
        let y0 = min(max(Int(floor(cy - halfTiles)), 0), count - 1)
        let y1 = min(max(Int(floor(cy + halfTiles)), 0), count - 1)

        if y0 <= y1, x0 <= x1 {
            for ty in y0...y1 {
                for txRaw in x0...x1 {
                    var tx = txRaw % count
                    if tx < 0 { tx += count }
                    let coord = TileCoord(z: z, x: tx, y: ty)
                    if seen.insert(coord).inserted {
                        out.append(coord)
                    }
                }
            }
        }
    }

    private static func tileDistSq(_ tile: TileCoord, center: SIMD2<Double>) -> Double {
        let countD = Double(1 << min(max(tile.z, 0), 22))
        let tx = (Double(tile.x) + 0.5) / countD
        let ty = (Double(tile.y) + 0.5) / countD
        var dx = abs(tx - center.x)
        if dx > 0.5 { dx = 1.0 - dx }
        let dy = ty - center.y
        return dx * dx + dy * dy
    }
}
