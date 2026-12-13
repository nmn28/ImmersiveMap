// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

import CoreGraphics
import Foundation
import Mvt
import PMTiles
import simd

// MARK: - Public Hit Result

/// Deduplicated tap-pick hit returned by `ImmersiveMapEndureController.pickMvtRoutes(...)`.
public struct EndureMvtRouteHit: Equatable, Sendable {
    public let id: String
    public let activityType: String
    public let username: String?
    public let displayName: String?
    public let distanceMeters: Double?
    public let createdAt: String?

    public init(id: String,
                activityType: String,
                username: String? = nil,
                displayName: String? = nil,
                distanceMeters: Double? = nil,
                createdAt: String? = nil) {
        self.id = id
        self.activityType = activityType
        self.username = username
        self.displayName = displayName
        self.distanceMeters = distanceMeters
        self.createdAt = createdAt
    }
}

// MARK: - Internal Configuration & Decoded Feature Model

struct EndureMvtRouteOverlayConfig: Equatable, Sendable {
    let id: String
    let urlTemplate: String
    let sourceLayer: String
    let minZoom: Int
    let maxZoom: Int
    let visible: Bool
    let filterActivityTypes: Set<String>?
    let selectedRouteIds: Set<String>
    let refreshNonce: UInt64

    func resolvedURL(z: Int, x: Int, y: Int) -> URL? {
        let resolved = urlTemplate
            .replacingOccurrences(of: "{z}", with: String(z))
            .replacingOccurrences(of: "{x}", with: String(x))
            .replacingOccurrences(of: "{y}", with: String(y))
        return URL(string: resolved)
    }

    func matchesActivityType(_ activityType: String) -> Bool {
        guard let filter = filterActivityTypes else { return true }
        if filter.contains(activityType) { return true }
        let lower = activityType.lowercased()
        return filter.contains(where: { $0.lowercased() == lower })
    }
}

struct EndureMvtRouteFeature: Equatable, Sendable {
    let hit: EndureMvtRouteHit
    let polylines: [[GeoCoordinate]]
}

struct EndureMvtTileKey: Hashable, Sendable {
    let overlayId: String
    let urlTemplate: String
    let sourceLayer: String
    let refreshNonce: UInt64
    let coord: EndureTileCoord
}

// MARK: - MVT Route Decoder, Tile Cache, Mesh Builder, & 44pt Screen-Space Picker

/// Thread-safe store for secondary MVT route overlay tiles (`endure-martin`),
/// handling async tile fetches, MVT decoding, activity filtering, Metal route
/// ribbon generation (with white selection glow underlays), and 44x44pt tap picking.
final class EndureMvtRouteTileStore: @unchecked Sendable {
    static let maxCachedTiles = 128

    private struct CacheEntry {
        let features: [EndureMvtRouteFeature]
        var lastUsedTick: UInt64
    }

    private let lock = NSLock()
    private var cache: [EndureMvtTileKey: CacheEntry] = [:]
    private var inFlight: Set<EndureMvtTileKey> = []
    private var failedAt: [EndureMvtTileKey: TimeInterval] = [:]
    private var activeVisibleTilesByOverlay: [String: [EndureTileCoord]] = [:]
    private var tick: UInt64 = 0
    private var dataRevision: UInt64 = 0

    var revision: UInt64 {
        lock.withLock { dataRevision }
    }

    func cachedFeatures(for key: EndureMvtTileKey) -> [EndureMvtRouteFeature]? {
        lock.withLock {
            guard var entry = cache[key] else { return nil }
            tick &+= 1
            entry.lastUsedTick = tick
            cache[key] = entry
            return entry.features
        }
    }

    func insertDecodedFeatures(_ features: [EndureMvtRouteFeature], for key: EndureMvtTileKey) {
        lock.withLock {
            inFlight.remove(key)
            failedAt.removeValue(forKey: key)
            tick &+= 1
            dataRevision &+= 1
            cache[key] = CacheEntry(features: features, lastUsedTick: tick)
            evictIfNeededLocked()
        }
    }

    func setVisibleTiles(_ tiles: [EndureTileCoord], forOverlayId overlayId: String) {
        lock.withLock {
            activeVisibleTilesByOverlay[overlayId] = tiles
        }
    }

    func invalidate(overlayId: String) {
        lock.withLock {
            cache = cache.filter { $0.key.overlayId != overlayId }
            inFlight = inFlight.filter { $0.overlayId != overlayId }
            failedAt = failedAt.filter { $0.key.overlayId != overlayId }
            dataRevision &+= 1
        }
    }

    func clear() {
        lock.withLock {
            cache.removeAll()
            inFlight.removeAll()
            failedAt.removeAll()
            activeVisibleTilesByOverlay.removeAll()
            dataRevision &+= 1
        }
    }

    func beginFetchIfNeeded(for key: EndureMvtTileKey, now: TimeInterval = Date().timeIntervalSinceReferenceDate) -> Bool {
        lock.withLock {
            if cache[key] != nil || inFlight.contains(key) {
                return false
            }
            if let lastFail = failedAt[key], now - lastFail < 15.0 {
                return false
            }
            inFlight.insert(key)
            return true
        }
    }

    func markFetchFailed(for key: EndureMvtTileKey, now: TimeInterval = Date().timeIntervalSinceReferenceDate) {
        lock.withLock {
            inFlight.remove(key)
            failedAt[key] = now
        }
    }

    /// Schedules an asynchronous fetch + MVT decode for `coord` if not cached or in-flight.
    func scheduleFetchIfNeeded(overlay: EndureMvtRouteOverlayConfig,
                               coord: EndureTileCoord,
                               session: URLSession = .shared,
                               onTileDecoded: @escaping @Sendable () -> Void) {
        let key = EndureMvtTileKey(
            overlayId: overlay.id,
            urlTemplate: overlay.urlTemplate,
            sourceLayer: overlay.sourceLayer,
            refreshNonce: overlay.refreshNonce,
            coord: coord
        )
        guard let url = overlay.resolvedURL(z: coord.z, x: coord.x, y: coord.y),
              beginFetchIfNeeded(for: key) else {
            return
        }

        Task.detached(priority: .utility) { [weak self] in
            guard let self else { return }
            do {
                var request = URLRequest(url: url)
                request.timeoutInterval = 15
                let (data, response) = try await session.data(for: request)
                if let http = response as? HTTPURLResponse {
                    if http.statusCode == 204 || http.statusCode == 404 {
                        // Empty tile (no routes here): cache empty array so we do not re-fetch.
                        self.insertDecodedFeatures([], for: key)
                        return
                    }
                    guard (200...299).contains(http.statusCode) else {
                        self.markFetchFailed(for: key)
                        return
                    }
                }
                let features = try Self.decodeTile(data: data, tile: coord, sourceLayer: overlay.sourceLayer)
                self.insertDecodedFeatures(features, for: key)
                onTileDecoded()
            } catch {
                self.markFetchFailed(for: key)
            }
        }
    }

    /// Builds Metal `EndureDrapedRoute` ribbon descriptors for all currently cached
    /// visible tiles of `overlay`, emitting white selection glow underlays first
    /// followed by colored activity route polylines.
    func buildDrapedRoutes(for overlay: EndureMvtRouteOverlayConfig,
                           visibleTiles: [EndureTileCoord],
                           zoom: Double) -> [EndureDrapedRoute] {
        guard overlay.visible else { return [] }

        let baseWidthMeters = Float(max(4.0, 26.0 * pow(2.0, 14.0 - zoom)))
        var underlays: [EndureDrapedRoute] = []
        var foregrounds: [EndureDrapedRoute] = []

        for coord in visibleTiles {
            let key = EndureMvtTileKey(
                overlayId: overlay.id,
                urlTemplate: overlay.urlTemplate,
                sourceLayer: overlay.sourceLayer,
                refreshNonce: overlay.refreshNonce,
                coord: coord
            )
            guard let features = cachedFeatures(for: key) else { continue }

            for feature in features where overlay.matchesActivityType(feature.hit.activityType) {
                let isSelected = overlay.selectedRouteIds.contains(feature.hit.id)
                let routeColor = Self.color(forActivityType: feature.hit.activityType)

                for (lineIdx, polyline) in feature.polylines.enumerated() where polyline.count >= 2 {
                    let routeIdBase = "\(overlay.id):\(coord.z)/\(coord.x)/\(coord.y):\(feature.hit.id):\(lineIdx)"

                    if isSelected {
                        let glowPoints = polyline.map { coord in
                            EndureDrapedRoutePoint(
                                latitude: coord.latitude,
                                longitude: coord.longitude,
                                elevationOffsetMeters: 0.35,
                                color: SIMD4<Float>(1.0, 1.0, 1.0, 0.96)
                            )
                        }
                        underlays.append(EndureDrapedRoute(
                            id: "\(routeIdBase):glow",
                            points: glowPoints,
                            widthMeters: baseWidthMeters * 2.25,
                            glowWidthFraction: 0.55,
                            progress: 1.0,
                            activeColor: SIMD4<Float>(1.0, 1.0, 1.0, 0.96),
                            remainingColor: SIMD4<Float>(1.0, 1.0, 1.0, 0.96)
                        ))
                    }

                    let linePoints = polyline.map { coord in
                        EndureDrapedRoutePoint(
                            latitude: coord.latitude,
                            longitude: coord.longitude,
                            elevationOffsetMeters: isSelected ? 0.55 : 0.42,
                            color: routeColor
                        )
                    }
                    foregrounds.append(EndureDrapedRoute(
                        id: routeIdBase,
                        points: linePoints,
                        widthMeters: isSelected ? baseWidthMeters * 1.25 : baseWidthMeters,
                        glowWidthFraction: isSelected ? 0.32 : 0.22,
                        progress: 1.0,
                        activeColor: routeColor,
                        remainingColor: routeColor
                    ))
                }
            }
        }

        return underlays + foregrounds
    }

    /// Screen-space polyline tap picker supporting a 44x44pt (`radiusPoints = 22.0`)
    /// hit region, returning deduplicated hits sorted by closest screen distance.
    func pickRoutes(at viewPoint: CGPoint,
                    viewportSize: CGSize,
                    radiusPoints: CGFloat = 22.0,
                    frameState: EndurePickFrameState,
                    overlays: [EndureMvtRouteOverlayConfig]) -> [EndureMvtRouteHit] {
        guard frameState.isFlatMode,
              viewportSize.width > 0,
              viewportSize.height > 0,
              radiusPoints > 0 else {
            return []
        }

        let visibleOverlays = overlays.filter(\.visible)
        guard visibleOverlays.isEmpty == false else { return [] }

        // Gather candidate features for visible overlays under lock.
        var candidateFeatures: [EndureMvtRouteFeature] = []
        lock.withLock {
            for overlay in visibleOverlays {
                if let visibleTiles = activeVisibleTilesByOverlay[overlay.id], visibleTiles.isEmpty == false {
                    for coord in visibleTiles {
                        let key = EndureMvtTileKey(
                            overlayId: overlay.id,
                            urlTemplate: overlay.urlTemplate,
                            sourceLayer: overlay.sourceLayer,
                            refreshNonce: overlay.refreshNonce,
                            coord: coord
                        )
                        if let entry = cache[key] {
                            for feature in entry.features where overlay.matchesActivityType(feature.hit.activityType) {
                                candidateFeatures.append(feature)
                            }
                        }
                    }
                } else {
                    // Fallback when tiles were injected or before first render frame records visible tiles.
                    for (key, entry) in cache where key.overlayId == overlay.id
                        && key.refreshNonce == overlay.refreshNonce
                        && key.sourceLayer == overlay.sourceLayer {
                        for feature in entry.features where overlay.matchesActivityType(feature.hit.activityType) {
                            candidateFeatures.append(feature)
                        }
                    }
                }
            }
        }

        guard candidateFeatures.isEmpty == false else { return [] }

        let radiusSq = radiusPoints * radiusPoints
        var bestById: [String: (distSq: CGFloat, hit: EndureMvtRouteHit)] = [:]

        for feature in candidateFeatures {
            var minDistSq = CGFloat.greatestFiniteMagnitude
            for polyline in feature.polylines where polyline.count >= 2 {
                var prevScreen: CGPoint?
                for geo in polyline {
                    let curScreen = projectToViewPoint(geo: geo, frameState: frameState, viewportSize: viewportSize)
                    if let p0 = prevScreen, let p1 = curScreen {
                        let dSq = pointToSegmentDistanceSquared(point: viewPoint, a: p0, b: p1)
                        if dSq < minDistSq {
                            minDistSq = dSq
                        }
                    }
                    prevScreen = curScreen
                }
            }

            if minDistSq <= radiusSq {
                if let existing = bestById[feature.hit.id] {
                    if minDistSq < existing.distSq {
                        bestById[feature.hit.id] = (minDistSq, feature.hit)
                    }
                } else {
                    bestById[feature.hit.id] = (minDistSq, feature.hit)
                }
            }
        }

        return bestById.values
            .sorted { lhs, rhs in
                if abs(lhs.distSq - rhs.distSq) > 1e-4 {
                    return lhs.distSq < rhs.distSq
                }
                return lhs.hit.id < rhs.hit.id
            }
            .map(\.hit)
    }

    // MARK: - MVT Protobuf Decoding (via ImmersiveMap's `Mvt` module)

    /// Decodes a raw or gzip-compressed MVT tile payload into geographic route features.
    static func decodeTile(data: Data,
                           tile: EndureTileCoord,
                           sourceLayer: String) throws -> [EndureMvtRouteFeature] {
        guard data.isEmpty == false else { return [] }
        let payload: Data
        if data.count >= 2 && data[data.startIndex] == 0x1F && data[data.startIndex + 1] == 0x8B {
            payload = try PMTilesGzip.decompress(data, compression: .gzip)
        } else {
            payload = data
        }

        let decodedTile = try MvtTileDecoder.decode(data: payload)
        let tileScale = Double(1 << tile.z)
        var results: [EndureMvtRouteFeature] = []

        for layer in decodedTile.layers {
            if sourceLayer.isEmpty == false && layer.name != sourceLayer {
                continue
            }
            let extent = max(Double(layer.extent), 1.0)
            for (featureIndex, feature) in layer.features.enumerated() {
                guard feature.type == .linestring else { continue }
                let rawLines = MvtGeometryDecoder.decodeLines(feature.geometry, in: decodedTile.sourceData)
                guard rawLines.isEmpty == false else { continue }

                var polylines: [[GeoCoordinate]] = []
                polylines.reserveCapacity(rawLines.count)
                for line in rawLines where line.count >= 2 {
                    var coords: [GeoCoordinate] = []
                    coords.reserveCapacity(line.count)
                    for pt in line {
                        let mercX = (Double(tile.x) + Double(pt.x) / extent) / tileScale
                        let mercY = (Double(tile.y) + Double(pt.y) / extent) / tileScale
                        let lng = mercX * 360.0 - 180.0
                        let n = Double.pi - 2.0 * Double.pi * mercY
                        let lat = atan(sinh(n)) * 180.0 / Double.pi
                        coords.append(GeoCoordinate(latitude: lat, longitude: lng))
                    }
                    polylines.append(coords)
                }
                guard polylines.isEmpty == false else { continue }

                let attrs = MvtAttributeDecoder.attributes(of: feature, in: layer, data: decodedTile.sourceData)
                let routeId = extractString(attrs["id"])
                    ?? extractString(attrs["route_id"])
                    ?? extractString(attrs["workout_id"])
                    ?? (feature.hasID ? String(feature.id) : "\(tile.z)_\(tile.x)_\(tile.y)_\(featureIndex)")
                let activityType = extractString(attrs["activity_type"])
                    ?? extractString(attrs["activityType"])
                    ?? "unknown"
                let username = extractString(attrs["username"])
                let displayName = extractString(attrs["display_name"]) ?? extractString(attrs["displayName"])
                let distanceMeters = extractDouble(attrs["distance_meters"])
                    ?? extractDouble(attrs["distanceMeters"])
                    ?? extractDouble(attrs["distance_m"])
                let createdAt = extractString(attrs["created_at"]) ?? extractString(attrs["createdAt"])

                let hit = EndureMvtRouteHit(
                    id: routeId,
                    activityType: activityType,
                    username: username,
                    displayName: displayName,
                    distanceMeters: distanceMeters,
                    createdAt: createdAt
                )
                results.append(EndureMvtRouteFeature(hit: hit, polylines: polylines))
            }
        }

        return results
    }

    // MARK: - Helpers

    /// Returns the Endure color for a given `activity_type` tag.
    static func color(forActivityType activityType: String) -> SIMD4<Float> {
        switch activityType.lowercased() {
        case "running", "run", "trail_run", "trail_running":
            return SIMD4<Float>(0.99, 0.36, 0.14, 0.92)
        case "cycling", "ride", "bike", "mountain_bike", "gravel_ride", "biking":
            return SIMD4<Float>(0.15, 0.56, 1.0, 0.92)
        case "hiking", "hike", "walking", "walk":
            return SIMD4<Float>(0.18, 0.78, 0.44, 0.92)
        case "swimming", "swim", "kayaking", "rowing", "paddle":
            return SIMD4<Float>(0.06, 0.74, 0.85, 0.92)
        case "skiing", "ski", "snowboarding", "nordic_ski":
            return SIMD4<Float>(0.55, 0.45, 0.98, 0.92)
        default:
            return SIMD4<Float>(0.98, 0.46, 0.18, 0.90)
        }
    }

    private func evictIfNeededLocked() {
        while cache.count > Self.maxCachedTiles {
            guard let oldestKey = cache.min(by: { $0.value.lastUsedTick < $1.value.lastUsedTick })?.key else {
                break
            }
            cache.removeValue(forKey: oldestKey)
        }
    }

    private func projectToViewPoint(geo: GeoCoordinate,
                                    frameState: EndurePickFrameState,
                                    viewportSize: CGSize) -> CGPoint? {
        let xy = ImmersiveMapProjection.flatWorldPosition(
            latitude: geo.latitude * .pi / 180.0,
            longitude: geo.longitude * .pi / 180.0,
            flatRenderPan: frameState.flatRenderPan,
            renderMapSize: frameState.renderMapSize
        )
        let clip = frameState.projectionView * SIMD4<Float>(xy.x, xy.y, 0.0, 1.0)
        guard clip.w > 1e-6 else { return nil }
        let ndcX = Double(clip.x / clip.w)
        let ndcY = Double(clip.y / clip.w)
        let vx = (ndcX + 1.0) * 0.5 * Double(viewportSize.width)
        let vy = (1.0 - ndcY) * 0.5 * Double(viewportSize.height)
        return CGPoint(x: vx, y: vy)
    }

    private func pointToSegmentDistanceSquared(point p: CGPoint, a: CGPoint, b: CGPoint) -> CGFloat {
        let abX = b.x - a.x
        let abY = b.y - a.y
        let apX = p.x - a.x
        let apY = p.y - a.y
        let abLenSq = abX * abX + abY * abY
        if abLenSq <= 1e-8 {
            return apX * apX + apY * apY
        }
        let t = max(0, min(1, (apX * abX + apY * abY) / abLenSq))
        let closestX = a.x + t * abX
        let closestY = a.y + t * abY
        let dx = p.x - closestX
        let dy = p.y - closestY
        return dx * dx + dy * dy
    }

    private static func extractString(_ value: MvtValue?) -> String? {
        guard let value else { return nil }
        switch value {
        case .string(let s): return s
        case .int(let n): return String(n)
        case .sint(let n): return String(n)
        case .uint(let n): return String(n)
        case .double(let d): return String(d)
        case .float(let f): return String(f)
        case .bool(let b): return b ? "true" : "false"
        case .absent: return nil
        }
    }

    private static func extractDouble(_ value: MvtValue?) -> Double? {
        guard let value else { return nil }
        switch value {
        case .double(let d): return d
        case .float(let f): return Double(f)
        case .int(let n): return Double(n)
        case .sint(let n): return Double(n)
        case .uint(let n): return Double(n)
        case .string(let s): return Double(s.trimmingCharacters(in: .whitespaces))
        case .bool, .absent: return nil
        }
    }
}
