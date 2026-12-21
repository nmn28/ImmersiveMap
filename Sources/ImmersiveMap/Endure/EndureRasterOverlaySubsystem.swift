// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

import CoreGraphics
import Foundation
import ImageIO
import Metal
import simd

// MARK: - Uniform & Config Contracts

/// Swift mirror of `RasterOverlayUniforms` in `endure_raster_overlay.metal` (80 bytes, 16-byte aligned).
struct EndureRasterOverlayUniforms {
    var projectionView: simd_float4x4
    var opacity: Float
    var depthBias: Float
    var premultiplied: Float
    var pad0: Float

    init(projectionView: simd_float4x4,
         opacity: Float,
         depthBias: Float = 0,
         premultiplied: Float = 1,
         pad0: Float = 0) {
        self.projectionView = projectionView
        self.opacity = opacity
        self.depthBias = depthBias
        self.premultiplied = premultiplied
        self.pad0 = pad0
    }
}

/// Configuration for a single external `{z}/{x}/{y}` raster tile overlay
/// (e.g., RainViewer/NOAA MRMS precipitation radar or CAMS AQI heatmap).
struct EndureRasterOverlayConfig: Equatable, Sendable {
    let id: String
    let urlTemplate: String
    let minZoom: Int
    let maxZoom: Int
    let opacity: Float
    let fadeStartZoom: Float
    let fadeEndZoom: Float
    let visible: Bool

    /// Computes zoom-interpolated opacity in `[0, 1]`.
    func effectiveOpacity(atZoom zoom: Float) -> Float {
        guard visible, opacity > 0.001 else { return 0 }
        let clampedBase = min(max(opacity, 0), 1)
        guard fadeEndZoom > fadeStartZoom else {
            return clampedBase
        }
        if zoom <= fadeStartZoom {
            return clampedBase
        }
        if zoom >= fadeEndZoom {
            return 0
        }
        let t = (zoom - fadeStartZoom) / (fadeEndZoom - fadeStartZoom)
        return clampedBase * (1.0 - t)
    }

    func resolvedURL(z: Int, x: Int, y: Int) -> URL? {
        let resolved = urlTemplate
            .replacingOccurrences(of: "{z}", with: String(z))
            .replacingOccurrences(of: "{x}", with: String(x))
            .replacingOccurrences(of: "{y}", with: String(y))
        return URL(string: resolved)
    }
}

// MARK: - Shared Visible Tile Frustum Helper

struct EndureTileCoord: Hashable, Sendable {
    let z: Int
    let x: Int
    let y: Int
}

enum EndureVisibleTileMath {
    /// Computes the set of visible slippy-map tiles at zoom clamped to `[minZoom, maxZoom]`
    /// for the current flat-mode `FrameContext`, capped to `maxTiles` around camera center
    /// so extreme low-angle horizons never trigger unbounded fetches.
    static func visibleTiles(frameContext: FrameContext,
                             minZoom: Int,
                             maxZoom: Int,
                             maxTiles: Int = 36) -> [EndureTileCoord] {
        guard frameContext.renderSurfaceMode == .flat else { return [] }
        let loZ = max(0, min(minZoom, maxZoom))
        let hiZ = max(loZ, maxZoom)
        let zoom = frameContext.planningZoom
        let tileZ = max(loZ, min(hiZ, Int(floor(zoom))))
        let n = 1 << tileZ

        let flatState = frameContext.resolvedPresentation.flatRenderState
        let invPV = frameContext.cameraUniform.matrix.inverse
        let centerMerc = frameContext.mapCameraState.centerWorldMercator
        let centerTileX = max(0, min(n - 1, Int(floor(centerMerc.x * Double(n)))))
        let centerTileY = max(0, min(n - 1, Int(floor(centerMerc.y * Double(n)))))

        // Intersect 4 viewport NDC corners + edge midpoints with the z=0 ground plane.
        let sampleNDC: [SIMD2<Float>] = [
            SIMD2<Float>(-1, -1), SIMD2<Float>(1, -1),
            SIMD2<Float>(1, 1), SIMD2<Float>(-1, 1),
            SIMD2<Float>(0, -1), SIMD2<Float>(0, 1),
            SIMD2<Float>(-1, 0), SIMD2<Float>(1, 0)
        ]

        var minMercX = centerMerc.x
        var maxMercX = centerMerc.x
        var minMercY = centerMerc.y
        var maxMercY = centerMerc.y

        for ndc in sampleNDC {
            let nearClip = invPV * SIMD4<Float>(ndc.x, ndc.y, 0.0, 1.0)
            let farClip = invPV * SIMD4<Float>(ndc.x, ndc.y, 1.0, 1.0)
            guard abs(nearClip.w) > 1e-6, abs(farClip.w) > 1e-6 else { continue }
            let nearW = SIMD3<Float>(nearClip.x, nearClip.y, nearClip.z) / nearClip.w
            let farW = SIMD3<Float>(farClip.x, farClip.y, farClip.z) / farClip.w
            let dir = farW - nearW
            guard abs(dir.z) > 1e-6 else { continue }
            let t = -nearW.z / dir.z
            guard t > 0 else { continue }
            let hit = nearW + dir * t
            let geo = EndurePickMath.geoCoordinate(
                fromFlatWorldXY: SIMD2<Float>(hit.x, hit.y),
                flatRenderPan: flatState.pan,
                renderMapSize: flatState.renderMapSize
            )
            let m = ImmersiveMapProjection.worldMercator(
                latitude: geo.latitude * .pi / 180.0,
                longitude: geo.longitude * .pi / 180.0
            )
            // Keep unwrapped relative to centerMerc.x to avoid antimeridian explosion.
            var dx = m.x - centerMerc.x
            if dx > 0.5 { dx -= 1.0 }
            if dx < -0.5 { dx += 1.0 }
            let unwrappedX = centerMerc.x + dx
            minMercX = min(minMercX, unwrappedX)
            maxMercX = max(maxMercX, unwrappedX)
            minMercY = min(minMercY, m.y)
            maxMercY = max(maxMercY, m.y)
        }

        // Clamp radial tile span around center to bound tile count under tilted cameras.
        let maxHalfSpan = max(1, Int(floor(sqrt(Double(maxTiles)) * 0.5)))
        let rawMinX = Int(floor(minMercX * Double(n)))
        let rawMaxX = Int(floor(maxMercX * Double(n)))
        let rawMinY = max(0, Int(floor(minMercY * Double(n))))
        let rawMaxY = min(n - 1, Int(floor(maxMercY * Double(n))))

        let minX = max(centerTileX - maxHalfSpan, rawMinX)
        let maxX = min(centerTileX + maxHalfSpan, rawMaxX)
        let minY = max(0, max(centerTileY - maxHalfSpan, rawMinY))
        let maxY = min(n - 1, min(centerTileY + maxHalfSpan, rawMaxY))

        var tiles: [EndureTileCoord] = []
        guard minX <= maxX, minY <= maxY else {
            return [EndureTileCoord(z: tileZ, x: centerTileX, y: centerTileY)]
        }
        tiles.reserveCapacity((maxX - minX + 1) * (maxY - minY + 1))
        for ty in minY...maxY {
            for rawX in minX...maxX {
                let wrappedX = ((rawX % n) + n) % n
                tiles.append(EndureTileCoord(z: tileZ, x: wrappedX, y: ty))
            }
        }
        if tiles.count > maxTiles {
            tiles.sort { a, b in
                let da = (a.x - centerTileX) * (a.x - centerTileX) + (a.y - centerTileY) * (a.y - centerTileY)
                let db = (b.x - centerTileX) * (b.x - centerTileX) + (b.y - centerTileY) * (b.y - centerTileY)
                return da < db
            }
            tiles = Array(tiles.prefix(maxTiles))
        }
        return tiles
    }
}

// MARK: - Raster Image Decoding & LRU Texture Cache (Max 64 Tiles)

struct EndureRasterTileKey: Hashable, Sendable {
    let overlayId: String
    let urlTemplate: String
    let coord: EndureTileCoord
}

/// Thread-safe LRU cache of decoded `MTLTexture` raster tiles (max 64 entries).
final class EndureRasterTileTextureCache: @unchecked Sendable {
    static let defaultMaxEntries = 64

    private struct Entry {
        let texture: MTLTexture
        let byteSize: Int
        var lastUsedTick: UInt64
    }

    private let lock = NSLock()
    private let maxEntries: Int
    private var entries: [EndureRasterTileKey: Entry] = [:]
    private var inFlight: Set<EndureRasterTileKey> = []
    private var failedAt: [EndureRasterTileKey: TimeInterval] = [:]
    private var tick: UInt64 = 0
    private var isTornDown: Bool = false

    init(maxEntries: Int = EndureRasterTileTextureCache.defaultMaxEntries) {
        self.maxEntries = max(1, maxEntries)
    }

    var count: Int {
        lock.withLock { entries.count }
    }

    var totalGpuBytes: Int {
        lock.withLock { entries.values.reduce(0) { $0 + $1.byteSize } }
    }

    func texture(for key: EndureRasterTileKey) -> MTLTexture? {
        lock.withLock {
            guard var entry = entries[key] else { return nil }
            tick &+= 1
            entry.lastUsedTick = tick
            entries[key] = entry
            return entry.texture
        }
    }

    func insert(_ texture: MTLTexture, byteSize: Int, for key: EndureRasterTileKey) {
        lock.withLock {
            inFlight.remove(key)
            guard isTornDown == false else { return }
            failedAt.removeValue(forKey: key)
            tick &+= 1
            entries[key] = Entry(texture: texture, byteSize: byteSize, lastUsedTick: tick)
            evictIfNeededLocked()
        }
    }

    func beginFetchIfNeeded(for key: EndureRasterTileKey, now: TimeInterval = Date().timeIntervalSinceReferenceDate) -> Bool {
        lock.withLock {
            guard isTornDown == false else { return false }
            if entries[key] != nil || inFlight.contains(key) {
                return false
            }
            if let lastFail = failedAt[key], now - lastFail < 15.0 {
                return false
            }
            inFlight.insert(key)
            return true
        }
    }

    func markFetchFailed(for key: EndureRasterTileKey, now: TimeInterval = Date().timeIntervalSinceReferenceDate) {
        lock.withLock {
            inFlight.remove(key)
            failedAt[key] = now
        }
    }

    func removeAll(forOverlayId overlayId: String) {
        lock.withLock {
            entries = entries.filter { $0.key.overlayId != overlayId }
            inFlight = inFlight.filter { $0.overlayId != overlayId }
            failedAt = failedAt.filter { $0.key.overlayId != overlayId }
        }
    }

    func clear() {
        lock.withLock {
            entries.removeAll()
            inFlight.removeAll()
            failedAt.removeAll()
        }
    }

    func teardown() {
        lock.withLock {
            isTornDown = true
            entries.removeAll()
            inFlight.removeAll()
            failedAt.removeAll()
        }
    }

    func reactivate() {
        lock.withLock {
            isTornDown = false
        }
    }

    private func evictIfNeededLocked() {
        while entries.count > maxEntries {
            guard let oldestKey = entries.min(by: { $0.value.lastUsedTick < $1.value.lastUsedTick })?.key else {
                break
            }
            entries.removeValue(forKey: oldestKey)
        }
    }

    /// Decodes PNG / WebP / JPEG image bytes via `ImageIO` into premultiplied RGBA8 bytes.
    static func decodeImageToRGBA8(_ data: Data) -> (rgba: Data, width: Int, height: Int)? {
        guard data.isEmpty == false,
              let source = CGImageSourceCreateWithData(data as CFData, nil),
              let cgImage = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            return nil
        }
        let width = cgImage.width
        let height = cgImage.height
        guard width > 0, height > 0 else { return nil }

        let bytesPerRow = width * 4
        var rgba = Data(count: height * bytesPerRow)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue

        let rendered: Bool = rgba.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress,
                  let ctx = CGContext(data: base,
                                      width: width,
                                      height: height,
                                      bitsPerComponent: 8,
                                      bytesPerRow: bytesPerRow,
                                      space: colorSpace,
                                      bitmapInfo: bitmapInfo) else {
                return false
            }
            ctx.clear(CGRect(x: 0, y: 0, width: width, height: height))
            ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        return rendered ? (rgba, width, height) : nil
    }
}

// MARK: - Render Subsystem

/// Fetches visible `{z}/{x}/{y}` PNG/WebP raster overlay tiles asynchronously into
/// a 64-tile LRU `MTLTexture` cache and draws them alpha-blended in `RenderLayer.appLayers`
/// with zoom-interpolated opacity.
final class EndureRasterOverlaySubsystem: RenderSubsystem, RenderPassAvailabilityProvider {
    let name: String = "EndureRasterOverlay"

    private struct PreparedTileDraw {
        let texture: MTLTexture
        let uniforms: EndureRasterOverlayUniforms
    }

    private let device: MTLDevice
    private let source: EndureRenderSource
    private let resources: EndureSharedResources
    private let depthDisabledState: MTLDepthStencilState
    private let session: URLSession
    let textureCache = EndureRasterTileTextureCache(maxEntries: EndureRasterTileTextureCache.defaultMaxEntries)

    private var activeOverlayIds: Set<String> = []
    private var preparedDraws: [PreparedTileDraw] = []

    init(device: MTLDevice,
         source: EndureRenderSource,
         resources: EndureSharedResources,
         depthDisabledState: MTLDepthStencilState,
         session: URLSession = .shared) {
        self.device = device
        self.source = source
        self.resources = resources
        self.depthDisabledState = depthDisabledState
        self.session = session
    }

    func update(frameContext: FrameContext) {
        preparedDraws.removeAll(keepingCapacity: true)

        guard let snapshot = source.currentEndureSnapshot() else {
            if activeOverlayIds.isEmpty == false {
                activeOverlayIds.removeAll()
                textureCache.clear()
            }
            return
        }
        textureCache.reactivate()

        let currentIds = Set(snapshot.rasterOverlays.map(\.id))
        let removedIds = activeOverlayIds.subtracting(currentIds)
        for removed in removedIds {
            textureCache.removeAll(forOverlayId: removed)
        }
        activeOverlayIds = currentIds

        guard frameContext.renderSurfaceMode == .flat, snapshot.rasterOverlays.isEmpty == false else {
            return
        }

        let zoom = Float(frameContext.planningZoom)
        let flatState = frameContext.resolvedPresentation.flatRenderState
        let mvp = frameContext.cameraUniform.matrix
        let cameraX = frameContext.mapCameraState.centerWorldMercator.x

        for overlay in snapshot.rasterOverlays {
            let alpha = overlay.effectiveOpacity(atZoom: zoom)
            guard alpha > 0.002 else { continue }

            let visibleTiles = EndureVisibleTileMath.visibleTiles(
                frameContext: frameContext,
                minZoom: overlay.minZoom,
                maxZoom: overlay.maxZoom
            )
            let countDouble = Double(1 << (visibleTiles.first?.z ?? overlay.minZoom))

            for coord in visibleTiles {
                let key = EndureRasterTileKey(overlayId: overlay.id, urlTemplate: overlay.urlTemplate, coord: coord)
                if let texture = textureCache.texture(for: key) {
                    let centreX = (Double(coord.x) + 0.5) / countDouble
                    let nearestWrap = Int8(clamping: Int((cameraX - centreX).rounded()))
                    let originAndSize = ImmersiveMapProjection.flatTileOriginAndSize(
                        x: coord.x,
                        y: coord.y,
                        z: coord.z,
                        worldWrap: nearestWrap,
                        flatRenderPan: flatState.pan,
                        renderMapSize: flatState.renderMapSize
                    )
                    let tileModel = simd_float4x4(columns: (
                        SIMD4<Float>(originAndSize.z, 0, 0, 0),
                        SIMD4<Float>(0, originAndSize.z, 0, 0),
                        SIMD4<Float>(0, 0, 1, 0),
                        SIMD4<Float>(originAndSize.x, originAndSize.y, 0, 1)
                    ))
                    let uniforms = EndureRasterOverlayUniforms(
                        projectionView: mvp * tileModel,
                        opacity: alpha,
                        depthBias: 0,
                        premultiplied: 1
                    )
                    preparedDraws.append(PreparedTileDraw(texture: texture, uniforms: uniforms))
                } else {
                    scheduleFetch(overlay: overlay, coord: coord, key: key)
                }
            }
        }
    }

    func contributePassAvailability(settings _: ImmersiveMapSettings,
                                    builder: inout RenderPassAvailabilityBuilder) {
        if preparedDraws.isEmpty == false {
            builder.appLayersEnabled = true
        }
    }

    func encode(layer: RenderLayer, encoder: MTLRenderCommandEncoder, frameContext: FrameContext) {
        guard layer == .appLayers,
              frameContext.renderSurfaceMode == .flat,
              preparedDraws.isEmpty == false else {
            return
        }

        encoder.pushDebugGroup("endureRasterOverlay")
        encoder.setRenderPipelineState(resources.rasterOverlayPipeline)
        encoder.setDepthStencilState(depthDisabledState)
        encoder.setFrontFacing(.counterClockwise)
        encoder.setCullMode(.none)
        encoder.setVertexBuffer(resources.rasterQuadVertexBuffer, offset: 0, index: 0)

        for draw in preparedDraws {
            var uniforms = draw.uniforms
            encoder.setVertexBytes(&uniforms, length: MemoryLayout<EndureRasterOverlayUniforms>.stride, index: 2)
            encoder.setFragmentBytes(&uniforms, length: MemoryLayout<EndureRasterOverlayUniforms>.stride, index: 0)
            encoder.setFragmentTexture(draw.texture, index: 0)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6)
        }

        encoder.popDebugGroup()
    }

    func handleMemoryWarning() {
        textureCache.clear()
    }

    func teardown() {
        preparedDraws.removeAll()
        activeOverlayIds.removeAll()
        textureCache.teardown()
    }

    deinit {
        textureCache.teardown()
    }

    private func scheduleFetch(overlay: EndureRasterOverlayConfig,
                               coord: EndureTileCoord,
                               key: EndureRasterTileKey) {
        guard let url = overlay.resolvedURL(z: coord.z, x: coord.x, y: coord.y),
              textureCache.beginFetchIfNeeded(for: key) else {
            return
        }
        let device = self.device
        let cache = self.textureCache
        let session = self.session
        let source = self.source

        Task.detached(priority: .utility) {
            do {
                var request = URLRequest(url: url)
                request.timeoutInterval = 15
                let (data, response) = try await session.data(for: request)
                if let http = response as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
                    cache.markFetchFailed(for: key)
                    return
                }
                guard let decoded = EndureRasterTileTextureCache.decodeImageToRGBA8(data),
                      let tex = EndureSharedResources.makeRGBA8Texture(
                        device: device,
                        data: decoded.rgba,
                        width: decoded.width,
                        height: decoded.height,
                        label: "EndureRaster \(overlay.id) \(coord.z)/\(coord.x)/\(coord.y)"
                      ) else {
                    cache.markFetchFailed(for: key)
                    return
                }
                cache.insert(tex, byteSize: decoded.width * decoded.height * 4, for: key)
                source.requestOverlayFrame()
            } catch {
                cache.markFetchFailed(for: key)
            }
        }
    }
}
