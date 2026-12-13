// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

import Foundation

/// Input geographic point for deterministic spatial clustering.
public struct EndureClusterPoint: Equatable, Sendable {
    public let id: String
    public let lng: Double
    public let lat: Double

    public init(id: String, lng: Double, lat: Double) {
        self.id = id
        self.lng = lng
        self.lat = lat
    }
}

/// Output cluster or standalone point produced by `EndureSpatialClusterer`.
public struct EndureClusterResult: Equatable, Sendable {
    public let id: String
    public let lng: Double
    public let lat: Double
    public let count: Int
    public let isCluster: Bool
    public let expansionZoom: Double
    public let memberIds: [String]

    public init(id: String,
                lng: Double,
                lat: Double,
                count: Int,
                isCluster: Bool,
                expansionZoom: Double,
                memberIds: [String]) {
        self.id = id
        self.lng = lng
        self.lat = lat
        self.count = count
        self.isCluster = isCluster
        self.expansionZoom = expansionZoom
        self.memberIds = memberIds
    }
}

/// Deterministic Mercator pixel-grid / greedy spatial clusterer matching
/// MapLibre & `ImmersiveMapCore::map_frame::cluster` (`clusterRadius = 50.0` pt,
/// `clusterMaxZoom = 14.0`, 512 pt WebMercator world tile scale).
public enum EndureSpatialClusterer {
    /// Standard MapLibre / ImmersiveMap logical tile size in points.
    private static let baseTileSizePoints: Double = 512.0
    private static let maxMercatorLatitudeDeg: Double = 85.05112877980659

    private struct GridCellKey: Hashable {
        let cx: Int64
        let cy: Int64
    }

    private struct ProjectedPoint {
        let point: EndureClusterPoint
        let mercX: Double
        let mercY: Double
        let px: Double
        let py: Double
        let cellX: Int64
        let cellY: Int64
    }

    /// Clusters `points` at the specified `zoom` level using a deterministic
    /// Mercator pixel-grid greedy algorithm.
    ///
    /// - Parameters:
    ///   - points: Geographic points to cluster.
    ///   - zoom: Current map zoom level.
    ///   - radiusPoints: Screen-space cluster radius in logical points (default `50.0`).
    ///   - maxZoom: Maximum zoom level at which points may cluster (default `14.0`).
    ///              Above `maxZoom`, every point is returned unclustered.
    public static func cluster(points: [EndureClusterPoint],
                               zoom: Double,
                               radiusPoints: Double = 50.0,
                               maxZoom: Double = 14.0) -> [EndureClusterResult] {
        guard points.isEmpty == false else { return [] }

        // Sort deterministically by point ID so output is invariant to input ordering.
        let ordered = points.sorted { lhs, rhs in
            if lhs.id != rhs.id { return lhs.id < rhs.id }
            if lhs.lng != rhs.lng { return lhs.lng < rhs.lng }
            return lhs.lat < rhs.lat
        }

        // Past maxZoom (or non-positive radius), return all points unclustered with exact coordinates.
        if zoom > maxZoom || radiusPoints <= 0 {
            return ordered.map { pt in
                EndureClusterResult(
                    id: pt.id,
                    lng: pt.lng,
                    lat: pt.lat,
                    count: 1,
                    isCluster: false,
                    expansionZoom: zoom,
                    memberIds: [pt.id]
                )
            }
        }

        let worldSize = baseTileSizePoints * pow(2.0, zoom)
        let cellSize = radiusPoints
        let radiusSq = radiusPoints * radiusPoints

        var projected: [ProjectedPoint] = []
        projected.reserveCapacity(ordered.count)
        var grid: [GridCellKey: [Int]] = [:]
        grid.reserveCapacity(ordered.count)

        for (index, pt) in ordered.enumerated() {
            let mx = mercatorX(longitude: pt.lng)
            let my = mercatorY(latitude: pt.lat)
            let px = mx * worldSize
            let py = my * worldSize
            let cx = Int64(floor(px / cellSize))
            let cy = Int64(floor(py / cellSize))
            let item = ProjectedPoint(point: pt, mercX: mx, mercY: my, px: px, py: py, cellX: cx, cellY: cy)
            projected.append(item)
            grid[GridCellKey(cx: cx, cy: cy), default: []].append(index)
        }

        var visited = [Bool](repeating: false, count: projected.count)
        var results: [EndureClusterResult] = []
        results.reserveCapacity(projected.count)

        for seedIdx in 0..<projected.count {
            if visited[seedIdx] { continue }
            visited[seedIdx] = true

            let seed = projected[seedIdx]
            var memberIndices: [Int] = [seedIdx]

            // Query 3x3 grid neighborhood around seed's cell.
            for dy in Int64(-1)...Int64(1) {
                for dx in Int64(-1)...Int64(1) {
                    let key = GridCellKey(cx: seed.cellX + dx, cy: seed.cellY + dy)
                    guard let bucket = grid[key] else { continue }
                    for candidateIdx in bucket {
                        if visited[candidateIdx] { continue }
                        let candidate = projected[candidateIdx]
                        let dpx = candidate.px - seed.px
                        let dpy = candidate.py - seed.py
                        if dpx * dpx + dpy * dpy <= radiusSq {
                            visited[candidateIdx] = true
                            memberIndices.append(candidateIdx)
                        }
                    }
                }
            }

            if memberIndices.count == 1 {
                results.append(EndureClusterResult(
                    id: seed.point.id,
                    lng: seed.point.lng,
                    lat: seed.point.lat,
                    count: 1,
                    isCluster: false,
                    expansionZoom: zoom,
                    memberIds: [seed.point.id]
                ))
            } else {
                memberIndices.sort()
                var sumMercX = 0.0
                var sumMercY = 0.0
                var memberIds: [String] = []
                memberIds.reserveCapacity(memberIndices.count)

                for idx in memberIndices {
                    let p = projected[idx]
                    sumMercX += p.mercX
                    sumMercY += p.mercY
                    memberIds.append(p.point.id)
                }

                let invCount = 1.0 / Double(memberIndices.count)
                let meanMercX = sumMercX * invCount
                let meanMercY = sumMercY * invCount
                let centroidLng = longitude(fromMercatorX: meanMercX)
                let centroidLat = latitude(fromMercatorY: meanMercY)

                let expZoom = computeExpansionZoom(
                    memberIndices: memberIndices,
                    projected: projected,
                    currentZoom: zoom,
                    radiusPoints: radiusPoints,
                    maxZoom: maxZoom
                )

                results.append(EndureClusterResult(
                    id: "cluster_\(memberIds[0])_\(memberIds.count)",
                    lng: centroidLng,
                    lat: centroidLat,
                    count: memberIds.count,
                    isCluster: true,
                    expansionZoom: expZoom,
                    memberIds: memberIds
                ))
            }
        }

        return results
    }

    /// Computes the minimum integer zoom level (above `currentZoom`, capped at `maxZoom + 1`)
    /// at which the furthest member separates beyond `radiusPoints` from the seed/centroid.
    private static func computeExpansionZoom(memberIndices: [Int],
                                             projected: [ProjectedPoint],
                                             currentZoom: Double,
                                             radiusPoints: Double,
                                             maxZoom: Double) -> Double {
        let capZoom = maxZoom + 1.0
        let seed = projected[memberIndices[0]]
        var maxNormDistSq = 0.0
        for idx in memberIndices.dropFirst() {
            let p = projected[idx]
            let dx = p.mercX - seed.mercX
            let dy = p.mercY - seed.mercY
            let dSq = dx * dx + dy * dy
            if dSq > maxNormDistSq {
                maxNormDistSq = dSq
            }
        }
        guard maxNormDistSq > 1e-24 else {
            return capZoom
        }
        let maxNormDist = sqrt(maxNormDistSq)
        // Separation condition: maxNormDist * 512 * 2^z > radiusPoints
        let exactZoom = log2(radiusPoints / (maxNormDist * baseTileSizePoints))
        let nextStep = max(floor(currentZoom) + 1.0, floor(exactZoom) + 1.0)
        return min(capZoom, nextStep)
    }

    @inline(__always)
    static func mercatorX(longitude: Double) -> Double {
        let wrapped = ((longitude + 180.0).truncatingRemainder(dividingBy: 360.0) + 360.0)
            .truncatingRemainder(dividingBy: 360.0)
        return wrapped / 360.0
    }

    @inline(__always)
    static func mercatorY(latitude: Double) -> Double {
        let clampedLat = max(-maxMercatorLatitudeDeg, min(maxMercatorLatitudeDeg, latitude))
        let sinLat = sin(clampedLat * .pi / 180.0)
        let clampedSin = max(-0.9999999999, min(0.9999999999, sinLat))
        let y = 0.5 - log((1.0 + clampedSin) / (1.0 - clampedSin)) / (4.0 * .pi)
        return max(0.0, min(1.0, y))
    }

    @inline(__always)
    static func longitude(fromMercatorX x: Double) -> Double {
        x * 360.0 - 180.0
    }

    @inline(__always)
    static func latitude(fromMercatorY y: Double) -> Double {
        let n = Double.pi - 2.0 * Double.pi * max(0.0, min(1.0, y))
        return atan(sinh(n)) * 180.0 / Double.pi
    }
}
