// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

import Foundation
import simd

/// CPU mesh builders for terrain-draped 3D route ribbons and 3D overlay volumes
/// (wildfire hotspot columns `frp*50`, 200m fire perimeters, AQI columns, smoke plumes).
enum EndureGeometryBuilders {
    struct BuiltRouteMesh {
        let originLat: Double
        let originLng: Double
        let vertices: [EndureRouteVertex]
        let indices: [UInt32]
        let route: EndureDrapedRoute
    }

    struct BuiltVolumeMesh {
        let originLat: Double
        let originLng: Double
        let vertices: [EndureVolumeVertex]
        let indices: [UInt32]
    }

    /// Builds a smooth mitered 3D ribbon draped onto terrain elevation sampled from
    /// `GroundReliefStore` (falling back to 0m when relief is unavailable).
    static func buildDrapedRouteMesh(route: EndureDrapedRoute,
                                     elevationSampler: (Double, Double) -> Double?) -> BuiltRouteMesh? {
        guard route.points.count >= 2 else { return nil }
        let origin = route.points[0]
        let originLat = origin.latitude
        let originLng = origin.longitude
        let cosLat = max(cos(originLat * .pi / 180.0), 0.01)
        let metersPerDegLat = 111_320.0
        let metersPerDegLng = metersPerDegLat * cosLat

        // Convert geographic points into local Z-up metric positions (+X east, +Y north, +Z up).
        var positions: [SIMD3<Float>] = []
        positions.reserveCapacity(route.points.count)
        var cumulativeDist: [Float] = [0]
        cumulativeDist.reserveCapacity(route.points.count)

        for (i, pt) in route.points.enumerated() {
            let east = Float((pt.longitude - originLng) * metersPerDegLng)
            let north = Float((pt.latitude - originLat) * metersPerDegLat)
            let terrainElev = elevationSampler(pt.longitude, pt.latitude) ?? 0
            let up = Float(terrainElev + pt.elevationOffsetMeters)
            let p = SIMD3<Float>(east, north, up)
            positions.append(p)
            if i > 0 {
                let d = simd_length(p - positions[i - 1])
                cumulativeDist.append(cumulativeDist[i - 1] + d)
            }
        }

        let totalDist = max(cumulativeDist.last ?? 1.0, 1e-4)
        let halfWidth = max(route.widthMeters * 0.5, 0.5)

        var vertices: [EndureRouteVertex] = []
        vertices.reserveCapacity(positions.count * 2)
        var indices: [UInt32] = []
        indices.reserveCapacity((positions.count - 1) * 6)

        for i in 0..<positions.count {
            let prev = i > 0 ? positions[i - 1] : positions[i]
            let curr = positions[i]
            let next = i + 1 < positions.count ? positions[i + 1] : positions[i]

            var dirA = SIMD2<Float>(curr.x - prev.x, curr.y - prev.y)
            var dirB = SIMD2<Float>(next.x - curr.x, next.y - curr.y)
            let lenA = simd_length(dirA)
            let lenB = simd_length(dirB)
            dirA = lenA > 1e-5 ? dirA / lenA : .zero
            dirB = lenB > 1e-5 ? dirB / lenB : .zero

            let perpA = SIMD2<Float>(-dirA.y, dirA.x)
            let perpB = SIMD2<Float>(-dirB.y, dirB.x)

            var miter: SIMD2<Float>
            var miterScale: Float = 1.0
            if i == 0 {
                miter = perpB
            } else if i == positions.count - 1 {
                miter = perpA
            } else {
                let sum = perpA + perpB
                let sumLen = simd_length(sum)
                if sumLen > 1e-4 {
                    miter = sum / sumLen
                    let denom = max(simd_dot(miter, perpA), 0.35)
                    miterScale = min(1.0 / denom, 2.2)
                } else {
                    miter = perpA
                }
            }

            let offset = miter * (halfWidth * miterScale)
            let progressV = cumulativeDist[i] / totalDist
            let ptColor = route.points[i].color
            let defaultWhite = SIMD4<Float>(1, 1, 1, 1)
            let color = (ptColor == defaultWhite) ? route.activeColor : ptColor

            let leftPos = SIMD3<Float>(curr.x - offset.x, curr.y - offset.y, curr.z)
            let rightPos = SIMD3<Float>(curr.x + offset.x, curr.y + offset.y, curr.z)

            vertices.append(EndureRouteVertex(pos: leftPos, uv: SIMD2<Float>(-1.0, progressV), color: color))
            vertices.append(EndureRouteVertex(pos: rightPos, uv: SIMD2<Float>(1.0, progressV), color: color))

            if i + 1 < positions.count {
                let base = UInt32(i * 2)
                indices.append(contentsOf: [base, base + 1, base + 2, base + 1, base + 3, base + 2])
            }
        }

        return BuiltRouteMesh(
            originLat: originLat,
            originLng: originLng,
            vertices: vertices,
            indices: indices,
            route: route
        )
    }

    /// Builds a single batched mesh for all 3D overlay volumes (wildfire hotspots,
    /// fire perimeters, AQI columns, and smoke plumes) anchored at the first volume.
    static func buildOverlayVolumesMesh(volumes: [EndureOverlayVolume],
                                        elevationSampler: (Double, Double) -> Double?) -> BuiltVolumeMesh? {
        guard let first = volumes.first else { return nil }
        let originLat = first.latitude
        let originLng = first.longitude
        let cosLat = max(cos(originLat * .pi / 180.0), 0.01)
        let metersPerDegLat = 111_320.0
        let metersPerDegLng = metersPerDegLat * cosLat

        var vertices: [EndureVolumeVertex] = []
        var indices: [UInt32] = []

        for volume in volumes {
            let cx = Float((volume.longitude - originLng) * metersPerDegLng)
            let cy = Float((volume.latitude - originLat) * metersPerDegLat)
            let baseElev = Float(volume.baseElevationMeters ?? (elevationSampler(volume.longitude, volume.latitude) ?? 0))

            switch volume.kind {
            case let .wildfireHotspot(frp, radiusMeters):
                // Wildfire hotspot column height scales as frp * 50 metres (minimum 20m).
                let height = max(20.0, frp * 50.0)
                appendCylinder(center: SIMD3<Float>(cx, cy, baseElev),
                               bottomRadius: max(radiusMeters, 4.0),
                               topRadius: max(radiusMeters * 0.45, 2.0),
                               height: height,
                               topOffsetXY: .zero,
                               segments: 12,
                               color: volume.color,
                               vertices: &vertices,
                               indices: &indices)

            case let .firePerimeter(radiusMeters, wallHeightMeters):
                // Glowing 200m (default) fire perimeter ring wall.
                appendRingWall(center: SIMD3<Float>(cx, cy, baseElev),
                               radius: max(radiusMeters, 10.0),
                               height: max(wallHeightMeters, 4.0),
                               segments: 32,
                               color: volume.color,
                               vertices: &vertices,
                               indices: &indices)

            case let .aqiColumn(_, heightMeters, radiusMeters):
                appendCylinder(center: SIMD3<Float>(cx, cy, baseElev),
                               bottomRadius: max(radiusMeters, 6.0),
                               topRadius: max(radiusMeters, 6.0),
                               height: max(heightMeters, 10.0),
                               topOffsetXY: .zero,
                               segments: 12,
                               color: volume.color,
                               vertices: &vertices,
                               indices: &indices)

            case let .smokePlume(heightMeters, radiusMeters, driftMeters):
                appendCylinder(center: SIMD3<Float>(cx, cy, baseElev),
                               bottomRadius: max(radiusMeters * 0.4, 6.0),
                               topRadius: max(radiusMeters * 2.2, 18.0),
                               height: max(heightMeters, 30.0),
                               topOffsetXY: driftMeters,
                               segments: 14,
                               color: volume.color,
                               vertices: &vertices,
                               indices: &indices)
            }
        }

        guard vertices.isEmpty == false, indices.isEmpty == false else { return nil }
        return BuiltVolumeMesh(originLat: originLat, originLng: originLng, vertices: vertices, indices: indices)
    }

    private static func appendCylinder(center: SIMD3<Float>,
                                       bottomRadius: Float,
                                       topRadius: Float,
                                       height: Float,
                                       topOffsetXY: SIMD2<Float>,
                                       segments: Int,
                                       color: SIMD4<Float>,
                                       vertices: inout [EndureVolumeVertex],
                                       indices: inout [UInt32]) {
        let baseIdx = UInt32(vertices.count)
        let topColor = SIMD4<Float>(color.x, color.y, color.z, color.w * 0.25)

        for i in 0...segments {
            let angle = Float(i) / Float(segments) * (2.0 * .pi)
            let ca = cos(angle)
            let sa = sin(angle)
            // Z-up outward normal (+X east, +Y north, +Z up)
            let n = simd_normalize(SIMD3<Float>(ca, sa, 0.2))
            let bot = SIMD3<Float>(center.x + ca * bottomRadius, center.y + sa * bottomRadius, center.z)
            let top = SIMD3<Float>(center.x + topOffsetXY.x + ca * topRadius,
                                   center.y + topOffsetXY.y + sa * topRadius,
                                   center.z + height)
            vertices.append(EndureVolumeVertex(pos: bot, normal: n, color: color, heightFrac: 0.0))
            vertices.append(EndureVolumeVertex(pos: top, normal: n, color: topColor, heightFrac: 1.0))
        }

        for i in 0..<segments {
            let a = baseIdx + UInt32(i * 2)
            let b = a + 1
            let c = a + 2
            let d = a + 3
            // RH CCW outward winding in Z-up: (bot_i, bot_i+1, top_i) and (bot_i+1, top_i+1, top_i)
            indices.append(contentsOf: [a, c, b, c, d, b])
        }
    }

    private static func appendRingWall(center: SIMD3<Float>,
                                       radius: Float,
                                       height: Float,
                                       segments: Int,
                                       color: SIMD4<Float>,
                                       vertices: inout [EndureVolumeVertex],
                                       indices: inout [UInt32]) {
        appendCylinder(center: center,
                       bottomRadius: radius,
                       topRadius: radius,
                       height: height,
                       topOffsetXY: .zero,
                       segments: segments,
                       color: color,
                       vertices: &vertices,
                       indices: &indices)
    }
}
