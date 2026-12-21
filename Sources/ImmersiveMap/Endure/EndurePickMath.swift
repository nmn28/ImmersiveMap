// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

import CoreGraphics
import Foundation
import simd

/// Coordinate transform helpers and unified ray-picking math for the Endure 3D World.
enum EndurePickMath {
    /// Builds the `EndureTileTransformUniforms` placing an Endure local metric space
    /// (`+X east, +Y up, +Z north`, origin at `(originLat, originLng)`) into ImmersiveMap's
    /// flat render world (`+X east, +Y north, +Z up`).
    static func makeFlatTransform(originLat: Double,
                                  originLng: Double,
                                  originElevationMeters: Double = 0,
                                  cameraUniform: CameraUniform,
                                  flatRenderPan: SIMD2<Double>,
                                  renderMapSize: Double,
                                  reliefDatumMetres: Float = 0,
                                  reliefStrength: Float = 0,
                                  reliefUnitsPerMetre: Float = 0,
                                  applyReliefToLocalY: Bool = false) -> EndureTileTransformUniforms {
        let latRad = originLat * .pi / 180.0
        let lngRad = originLng * .pi / 180.0
        let originXY = ImmersiveMapProjection.flatWorldPosition(
            latitude: latRad,
            longitude: lngRad,
            flatRenderPan: flatRenderPan,
            renderMapSize: renderMapSize
        )
        let unitsPerMeter = Float(ImmersiveMapProjection.worldUnitsPerMeter(
            latitudeRadians: latRad,
            renderMapSize: renderMapSize
        ))
        // Ground-relative Endure layers (buildings, kits, props, water) ALWAYS scale local
        // metric heights uniformly by `unitsPerMeter` (`tile_u`) with `originZ = 0`; terrain
        // lift is applied in world Z so architectural heights are never stretched by `strength`.
        // Only CPU-draped absolute-MSL meshes (routes/volumes) opt into `applyReliefToLocalY`.
        let useReliefY = applyReliefToLocalY && reliefStrength > 0.001 && reliefUnitsPerMetre > 0
        let zScale = useReliefY ? (reliefUnitsPerMetre * reliefStrength) : unitsPerMeter
        let originZ: Float
        if useReliefY {
            originZ = (Float(originElevationMeters) - reliefDatumMetres) * reliefUnitsPerMetre * reliefStrength
        } else {
            originZ = Float(originElevationMeters) * unitsPerMeter
        }

        // Local (+X east, +Y up, +Z north) -> World (+X east, +Y north, +Z up)
        let modelToWorld = simd_float4x4(columns: (
            SIMD4<Float>(unitsPerMeter, 0, 0, 0),
            SIMD4<Float>(0, 0, zScale, 0),
            SIMD4<Float>(0, unitsPerMeter, 0, 0),
            SIMD4<Float>(originXY.x, originXY.y, originZ, 1)
        ))
        let mvp = cameraUniform.matrix * modelToWorld

        let safeScale = max(unitsPerMeter, 1e-9)
        let safeZScale = max(zScale, 1e-9)
        let eyeDelta = cameraUniform.eye - SIMD3<Float>(originXY.x, originXY.y, originZ)
        let cameraLocal = SIMD3<Float>(
            eyeDelta.x / safeScale,
            eyeDelta.z / safeZScale,
            eyeDelta.y / safeScale
        )

        // Continuous world-relative metre offset from map center for seamless procedural noise/water.
        let worldOffsetMeters = SIMD3<Float>(
            originXY.x / safeScale,
            Float(originElevationMeters),
            originXY.y / safeScale
        )

        return EndureTileTransformUniforms(
            mvp: mvp,
            modelToWorld: modelToWorld,
            cameraLocalPos: SIMD4<Float>(cameraLocal.x, cameraLocal.y, cameraLocal.z, 1.0 / safeScale),
            tileWorldOffset: SIMD4<Float>(worldOffsetMeters.x, worldOffsetMeters.y, worldOffsetMeters.z, 0)
        )
    }

    /// Involution swapping Y and Z axes (`S * S = I`, `det(S) = -1`) for converting
    /// Y-up local matrices into Z-up local matrices via conjugation `S * M * S`.
    static let swapYZMatrix = simd_float4x4(columns: (
        SIMD4<Float>(1, 0, 0, 0),
        SIMD4<Float>(0, 0, 1, 0),
        SIMD4<Float>(0, 1, 0, 0),
        SIMD4<Float>(0, 0, 0, 1)
    ))

    /// Builds the 80-byte pure Z-up `EndureBuildingTile` / `EndureKitTileUniform` mapping
    /// ground-relative tile-local Z-up metres (`+X east, +Y north, +Z up`) uniformly by
    /// `tile_u` (`unitsPerMeter`) with `originZ = 0`; terrain lift is applied in world Z.
    static func makeKitTileUniform(originLat: Double,
                                   originLng: Double,
                                   flatRenderPan: SIMD2<Double>,
                                   renderMapSize: Double) -> EndureKitTileUniform {
        let latRad = originLat * .pi / 180.0
        let lngRad = originLng * .pi / 180.0
        let originXY = ImmersiveMapProjection.flatWorldPosition(
            latitude: latRad,
            longitude: lngRad,
            flatRenderPan: flatRenderPan,
            renderMapSize: renderMapSize
        )
        let unitsPerMeter = Float(ImmersiveMapProjection.worldUnitsPerMeter(
            latitudeRadians: latRad,
            renderMapSize: renderMapSize
        ))

        let model = simd_float4x4(columns: (
            SIMD4<Float>(unitsPerMeter, 0, 0, 0),
            SIMD4<Float>(0, unitsPerMeter, 0, 0),
            SIMD4<Float>(0, 0, unitsPerMeter, 0),
            SIMD4<Float>(originXY.x, originXY.y, 0, 1)
        ))
        return EndureKitTileUniform(
            model: model,
            originAndScale: SIMD4<Float>(originXY.x, originXY.y, 0, unitsPerMeter)
        )
    }

    /// Builds the 80-byte pure Z-up `EndureWaterTile` for `endure_water.metal`
    /// (`originMetres.xy` = continuous world-relative metre offset, `originMetres.z` = `tileU`).
    static func makeWaterTileUniform(originLat: Double,
                                     originLng: Double,
                                     flatRenderPan: SIMD2<Double>,
                                     renderMapSize: Double) -> EndureWaterTile {
        let tile = makeKitTileUniform(
            originLat: originLat,
            originLng: originLng,
            flatRenderPan: flatRenderPan,
            renderMapSize: renderMapSize
        )
        let safeScale = max(tile.originAndScale.w, 1e-9)
        return EndureWaterTile(
            model: tile.model,
            originMetres: SIMD4<Float>(
                tile.originAndScale.x / safeScale,
                tile.originAndScale.y / safeScale,
                tile.originAndScale.w,
                0
            )
        )
    }

    /// Builds the 96-byte Z-up `EndureOverlayCamera` for CPU-draped routes and overlay volumes
    /// whose vertices are stored in local Z-up metres relative to `(originLat, originLng)`.
    static func makeOverlayCamera(originLat: Double,
                                  originLng: Double,
                                  cameraUniform: CameraUniform,
                                  flatRenderPan: SIMD2<Double>,
                                  renderMapSize: Double,
                                  reliefDatumMetres: Float = 0,
                                  reliefStrength: Float = 0,
                                  reliefUnitsPerMetre: Float = 0,
                                  applyReliefToLocalZ: Bool = true,
                                  overlayParams: SIMD4<Float> = .zero) -> EndureOverlayCamera {
        let latRad = originLat * .pi / 180.0
        let lngRad = originLng * .pi / 180.0
        let originXY = ImmersiveMapProjection.flatWorldPosition(
            latitude: latRad,
            longitude: lngRad,
            flatRenderPan: flatRenderPan,
            renderMapSize: renderMapSize
        )
        let unitsPerMeter = Float(ImmersiveMapProjection.worldUnitsPerMeter(
            latitudeRadians: latRad,
            renderMapSize: renderMapSize
        ))
        let useReliefZ = applyReliefToLocalZ && reliefStrength > 0.001 && reliefUnitsPerMetre > 0
        let zScale = useReliefZ ? (reliefUnitsPerMetre * reliefStrength) : unitsPerMeter
        let originZ: Float = useReliefZ ? (-reliefDatumMetres * reliefUnitsPerMetre * reliefStrength) : 0

        let modelToWorld = simd_float4x4(columns: (
            SIMD4<Float>(unitsPerMeter, 0, 0, 0),
            SIMD4<Float>(0, unitsPerMeter, 0, 0),
            SIMD4<Float>(0, 0, zScale, 0),
            SIMD4<Float>(originXY.x, originXY.y, originZ, 1)
        ))
        let safeScale = max(unitsPerMeter, 1e-9)
        let safeZScale = max(zScale, 1e-9)
        let eyeDelta = cameraUniform.eye - SIMD3<Float>(originXY.x, originXY.y, originZ)
        let camLocal = SIMD3<Float>(
            eyeDelta.x / safeScale,
            eyeDelta.y / safeScale,
            eyeDelta.z / safeZScale
        )
        return EndureOverlayCamera(
            projectionView: cameraUniform.matrix * modelToWorld,
            cameraPos: SIMD4<Float>(camLocal.x, camLocal.y, camLocal.z, 1.0),
            overlayParams: overlayParams
        )
    }

    /// Computes a camera-relative float64 -> float32 instance transform matrix in local metres
    /// relative to `(anchorLat, anchorLng)`, plus horizontal distance from the camera in metres.
    static func makeInstanceMatrix(input: EndureInstanceInput,
                                   anchorLat: Double,
                                   anchorLng: Double,
                                   anchorElevationMeters: Double,
                                   cameraLat: Double,
                                   cameraLng: Double,
                                   overrideUpMeters: Double? = nil) -> (model: simd_float4x4, distanceMeters: Float) {
        let metersPerDegLat = 111_320.0
        let cosAnchor = max(cos(anchorLat * .pi / 180.0), 0.01)
        let eastM = (input.longitude - anchorLng) * metersPerDegLat * cosAnchor
        let northM = (input.latitude - anchorLat) * metersPerDegLat
        let upM = overrideUpMeters ?? (input.elevationMeters - anchorElevationMeters)

        let cosCam = max(cos(cameraLat * .pi / 180.0), 0.01)
        let camEast = (input.longitude - cameraLng) * metersPerDegLat * cosCam
        let camNorth = (input.latitude - cameraLat) * metersPerDegLat
        let distM = Float(hypot(camEast, camNorth))

        let translation = matrix_float4x4(columns: (
            SIMD4<Float>(1, 0, 0, 0),
            SIMD4<Float>(0, 1, 0, 0),
            SIMD4<Float>(0, 0, 1, 0),
            SIMD4<Float>(Float(eastM), Float(upM), Float(northM), 1)
        ))

        let rotY = rotationY(input.yawRadians)
        let rotX = rotationX(input.pitchRadians)
        let rotZ = rotationZ(input.rollRadians)
        let scaleM = simd_float4x4(diagonal: SIMD4<Float>(input.scale.x, input.scale.y, input.scale.z, 1))

        var model = translation * rotY * rotX * rotZ * scaleM
        if let local = input.localMatrix {
            model = model * local
        }
        return (model, distM)
    }

    static func rotationY(_ radians: Float) -> simd_float4x4 {
        let c = cos(radians)
        let s = sin(radians)
        return simd_float4x4(columns: (
            SIMD4<Float>(c, 0, -s, 0),
            SIMD4<Float>(0, 1, 0, 0),
            SIMD4<Float>(s, 0, c, 0),
            SIMD4<Float>(0, 0, 0, 1)
        ))
    }

    static func rotationX(_ radians: Float) -> simd_float4x4 {
        let c = cos(radians)
        let s = sin(radians)
        return simd_float4x4(columns: (
            SIMD4<Float>(1, 0, 0, 0),
            SIMD4<Float>(0, c, s, 0),
            SIMD4<Float>(0, -s, c, 0),
            SIMD4<Float>(0, 0, 0, 1)
        ))
    }

    static func rotationZ(_ radians: Float) -> simd_float4x4 {
        let c = cos(radians)
        let s = sin(radians)
        return simd_float4x4(columns: (
            SIMD4<Float>(c, s, 0, 0),
            SIMD4<Float>(-s, c, 0, 0),
            SIMD4<Float>(0, 0, 1, 0),
            SIMD4<Float>(0, 0, 0, 1)
        ))
    }

    /// Converts a world point in ImmersiveMap flat space back to `(latitudeDegrees, longitudeDegrees)`.
    static func geoCoordinate(fromFlatWorldXY xy: SIMD2<Float>,
                              flatRenderPan: SIMD2<Double>,
                              renderMapSize: Double) -> (latitude: Double, longitude: Double) {
        let halfMap = max(renderMapSize * 0.5, 1e-9)
        let xNorm = ImmersiveMapProjection.wrapNormalizedWorldX(
            (Double(xy.x) + halfMap - flatRenderPan.x * halfMap) / max(renderMapSize, 1e-9)
        )
        let yMerc = Double(xy.y) / halfMap + flatRenderPan.y
        let yNorm = ImmersiveMapProjection.clampNormalizedWorldY((1.0 - yMerc) * 0.5)
        let latDeg = ImmersiveMapProjection.latitude(fromNormalizedWorldY: yNorm) * 180.0 / .pi
        let lngDeg = ImmersiveMapProjection.longitude(fromNormalizedWorldX: xNorm) * 180.0 / .pi
        return (latDeg, lngDeg)
    }

    /// Ray-sphere intersection returning positive hit distance `t`, or nil.
    static func intersectRaySphere(origin ro: SIMD3<Float>,
                                   direction rd: SIMD3<Float>,
                                   center: SIMD3<Float>,
                                   radius: Float) -> Float? {
        guard radius > 0 else { return nil }
        // Numerically stable closest-point formulation avoids Float32 catastrophic
        // cancellation in `b*b - (dot(oc,oc) - r*r)` when camera distance >> radius.
        let toCenter = center - ro
        let proj = simd_dot(toCenter, rd)
        let perp = toCenter - proj * rd
        let halfChordSq = radius * radius - simd_dot(perp, perp)
        guard halfChordSq >= 0 else { return nil }
        let halfChord = sqrt(halfChordSq)
        let t0 = proj - halfChord
        if t0 > 0 { return t0 }
        let t1 = proj + halfChord
        return t1 > 0 ? t1 : nil
    }

    /// Ray-AABB intersection returning positive entry distance `t`, or nil.
    static func intersectRayAABB(origin ro: SIMD3<Float>,
                                 direction rd: SIMD3<Float>,
                                 minBounds: SIMD3<Float>,
                                 maxBounds: SIMD3<Float>) -> Float? {
        var tMin: Float = 0
        var tMax: Float = .greatestFiniteMagnitude
        for axis in 0..<3 {
            let d = rd[axis]
            let o = ro[axis]
            if abs(d) < 1e-7 {
                if o < minBounds[axis] || o > maxBounds[axis] {
                    return nil
                }
            } else {
                let invD = 1.0 / d
                var t0 = (minBounds[axis] - o) * invD
                var t1 = (maxBounds[axis] - o) * invD
                if t0 > t1 { swap(&t0, &t1) }
                tMin = max(tMin, t0)
                tMax = min(tMax, t1)
                if tMax < tMin { return nil }
            }
        }
        return tMin >= 0 ? tMin : (tMax >= 0 ? tMax : nil)
    }

    /// Unified ray-pick pipeline:
    /// nearest 3D solid {instanced props, kit spans, model-archive/landmark models, procedural spans}
    /// by flat render-world ray distance `t > 0` (smallest `t` wins) -> water -> scene models -> ground.
    static func pick(viewPoint: CGPoint,
                     viewportSize: CGSize,
                     frameState: EndurePickFrameState,
                     instancedBatches: [String: EndureInstancedBatchPayload],
                     buildingTiles: [String: EndureProceduralBuildingTilePayload],
                     kitTiles: [String: EndureKitTilePayload] = [:],
                     waterTiles: [String: EndureWaterTilePayload],
                     elevationSampler: ((Double, Double) -> Double?)?,
                     sceneModelHitTester: ((CGPoint, CGSize) -> (id: UInt64, coordinate: GeoCoordinate)?)?) -> EndurePickResult? {
        guard frameState.isFlatMode, viewportSize.width > 0, viewportSize.height > 0 else {
            return nil
        }
        let ndcX = Float(viewPoint.x / viewportSize.width) * 2.0 - 1.0
        let ndcY = 1.0 - Float(viewPoint.y / viewportSize.height) * 2.0

        let nearClip = frameState.inverseProjectionView * SIMD4<Float>(ndcX, ndcY, 0.0, 1.0)
        let farClip = frameState.inverseProjectionView * SIMD4<Float>(ndcX, ndcY, 1.0, 1.0)
        guard abs(nearClip.w) > 1e-7, abs(farClip.w) > 1e-7 else { return nil }

        let nearWorld = SIMD3<Float>(nearClip.x, nearClip.y, nearClip.z) / nearClip.w
        let farWorld = SIMD3<Float>(farClip.x, farClip.y, farClip.z) / farClip.w
        let rayVec = farWorld - nearWorld
        let rayLen = simd_length(rayVec)
        guard rayLen > 1e-7 else { return nil }
        let ro = nearWorld
        let rd = rayVec / rayLen

        // Helper to convert world distance to approximate ground metres at a latitude.
        func worldUnitsPerMeter(lat: Double) -> Float {
            Float(ImmersiveMapProjection.worldUnitsPerMeter(
                latitudeRadians: lat * .pi / 180.0,
                renderMapSize: frameState.renderMapSize
            ))
        }

        // 1. Nearest 3D solid across {instanced props, kit building spans, model-archive/landmark
        // models, procedural building spans}. Every hit parameter `t` is measured along the exact
        // same flat render-world ray `(ro, rd)` with unit `rd` (affine inverse-transform ray tests
        // in `SceneModelPickMath` leave local direction unnormalized so `t` stays in world units);
        // smallest `t > 0` wins.
        let reliefActive = frameState.reliefStrength > 0.001 && frameState.reliefUnitsPerMetre > 0
        let reliefWorldPerM = frameState.reliefUnitsPerMetre * frameState.reliefStrength
        var bestSolid: (t: Float, result: EndurePickResult)?

        func considerSolidHit(t: Float, result: EndurePickResult) {
            guard t.isFinite, t > 0 else { return }
            if bestSolid == nil || t < bestSolid!.t {
                bestSolid = (t, result)
            }
        }

        // 1a. Instanced props / scatter / landmarks (respecting zoom prefix-thinning).
        for (batchKey, batch) in instancedBatches {
            guard batch.instances.isEmpty == false else { continue }
            var batchMaxDist: Double = 0.0
            for inst in batch.instances {
                batchMaxDist = max(batchMaxDist, EndureWorldRenderSubsystem.resolvePropMaxDistanceMeters(inst))
            }
            let share = EndureWorldRenderSubsystem.propDensityShare(maxDrawDistanceMeters: batchMaxDist,
                                                                    zoom: frameState.planningZoom)
            let prefixCount = EndureWorldRenderSubsystem.propThinnedCount(instanceCount: batch.instances.count,
                                                                          share: share)
            guard prefixCount > 0 else { continue }
            let cachedGrounds = frameState.propGroundMetersByBatch[batchKey]
            for instanceIndex in 0..<prefixCount {
                let instance = batch.instances[instanceIndex]
                let latRad = instance.latitude * .pi / 180.0
                let lngRad = instance.longitude * .pi / 180.0
                let xy = ImmersiveMapProjection.flatWorldPosition(
                    latitude: latRad,
                    longitude: lngRad,
                    flatRenderPan: frameState.flatRenderPan,
                    renderMapSize: frameState.renderMapSize
                )
                if frameState.archiveModelFootprints.contains(flatWorldXY: xy) {
                    continue
                }
                let upm = worldUnitsPerMeter(lat: instance.latitude)
                let z: Float
                if instance.relativeToGround {
                    if reliefActive {
                        var groundM: Float
                        if let cachedGrounds, instanceIndex < cachedGrounds.count {
                            groundM = cachedGrounds[instanceIndex]
                        } else if let sampled = elevationSampler?(instance.longitude, instance.latitude) {
                            groundM = Float(sampled)
                        } else {
                            groundM = frameState.reliefDatumMetres
                        }
                        if instance.clampSeaLevel {
                            groundM = max(0, groundM)
                        }
                        z = (groundM - frameState.reliefDatumMetres) * reliefWorldPerM
                            + Float(instance.elevationMeters) * upm
                    } else {
                        z = Float(instance.elevationMeters) * upm
                    }
                } else {
                    z = reliefActive
                        ? (Float(instance.elevationMeters) - frameState.reliefDatumMetres) * reliefWorldPerM
                        : Float(instance.elevationMeters) * upm
                }
                let radiusWorld = max(instance.boundingRadiusMeters, 1.0) * upm
                let center = SIMD3<Float>(xy.x, xy.y, z + radiusWorld * 0.5)
                if let t = intersectRaySphere(origin: ro, direction: rd, center: center, radius: radiusWorld),
                   t.isFinite, t > 0 {
                    let distM = t / max(upm, 1e-9)
                    considerSolidHit(
                        t: t,
                        result: .prop(batchKey: batchKey,
                                      assetId: batch.assetId,
                                      instanceId: instance.id,
                                      latitude: instance.latitude,
                                      longitude: instance.longitude,
                                      distanceMeters: distM)
                    )
                }
            }
        }

        // 1b. Pack-building kit spans (lifted by EndureReliefResolver displacement terrain;
        // skipped below KIT_MINIMUM_ZOOM = 14.5 or outside KIT_MAX_DRAW_DISTANCE_METRES = 600 m).
        if frameState.planningZoom >= EndureWorldRenderSubsystem.kitMinimumZoom {
            for (tileKey, kitTile) in kitTiles where kitTile.buildingPickSpans.isEmpty == false {
                if let activeKeys = frameState.activeKitTileKeys, activeKeys.contains(tileKey) == false {
                    continue
                }
                let latRad = kitTile.tileLat * .pi / 180.0
                let lngRad = kitTile.tileLng * .pi / 180.0
                let originXY = ImmersiveMapProjection.flatWorldPosition(
                    latitude: latRad,
                    longitude: lngRad,
                    flatRenderPan: frameState.flatRenderPan,
                    renderMapSize: frameState.renderMapSize
                )
                let upm = worldUnitsPerMeter(lat: kitTile.tileLat)
                let safeUpm = max(upm, 1e-9)
                let cachedKitLifts = frameState.kitLiftsByTile[tileKey]
                let cosLat = max(cos(latRad), 0.01)

                for (spanIndex, span) in kitTile.buildingPickSpans.enumerated() {
                    let bLat = kitTile.tileLat + Double(span.centroidMeters.y) / 111_320.0
                    let bLng = kitTile.tileLng + Double(span.centroidMeters.x) / (111_320.0 * cosLat)
                    let liftWorldZ: Float
                    if reliefActive {
                        if let cachedKitLifts, spanIndex < cachedKitLifts.count {
                            liftWorldZ = (cachedKitLifts[spanIndex] - frameState.reliefDatumMetres) * reliefWorldPerM
                        } else if let sampled = elevationSampler?(bLng, bLat) {
                            liftWorldZ = (Float(sampled) - frameState.reliefDatumMetres) * reliefWorldPerM
                        } else {
                            liftWorldZ = 0
                        }
                    } else {
                        liftWorldZ = 0
                    }

                    let minW = SIMD3<Float>(
                        originXY.x + span.minMeters.x * upm,
                        originXY.y + span.minMeters.z * upm,
                        liftWorldZ + span.minMeters.y * upm
                    )
                    let maxW = SIMD3<Float>(
                        originXY.x + span.maxMeters.x * upm,
                        originXY.y + span.maxMeters.z * upm,
                        liftWorldZ + span.maxMeters.y * upm
                    )
                    let lo = simd_min(minW, maxW)
                    let hi = simd_max(minW, maxW)
                    let clampedEye = simd_clamp(frameState.cameraEyeWorld, lo, hi)
                    let eyeDistM = simd_length(frameState.cameraEyeWorld - clampedEye) / safeUpm
                    if eyeDistM > EndureWorldRenderSubsystem.kitMaxDrawDistanceMetres {
                        continue
                    }

                    if let t = intersectRayAABB(origin: ro, direction: rd, minBounds: lo, maxBounds: hi),
                       t.isFinite, t > 0 {
                        let distM = t / safeUpm
                        considerSolidHit(
                            t: t,
                            result: .proceduralBuilding(tileKey: tileKey,
                                                        osmId: span.osmId,
                                                        seed: span.seed,
                                                        latitude: bLat,
                                                        longitude: bLng,
                                                        distanceMeters: distM,
                                                        modelId: nil,
                                                        landmarkSlug: nil)
                        )
                    }
                }
            }
        }

        // 1c. Model-archive & landmark tiles drawn this frame (via SceneModelPickMath, respecting landmarksOnly).
        if frameState.drawnArchiveModelTiles.isEmpty == false {
            let pickRay = SceneModelPickMath.Ray(origin: ro, direction: rd)
            for drawnTile in frameState.drawnArchiveModelTiles {
                for model in drawnTile.pickableModels {
                    if drawnTile.landmarksOnly && model.isLandmark == false {
                        continue
                    }
                    if let t = SceneModelPickMath.intersectionDistance(
                        ray: pickRay,
                        boundsMin: model.boundsMin,
                        boundsMax: model.boundsMax,
                        inverseModelMatrix: drawnTile.inverseModelMatrix
                    ), t.isFinite, t > 0 {
                        let upm = worldUnitsPerMeter(lat: model.latitude)
                        let distM = t / max(upm, 1e-9)
                        considerSolidHit(
                            t: t,
                            result: .proceduralBuilding(tileKey: drawnTile.tileKey,
                                                        osmId: model.primaryOsmId ?? 0,
                                                        seed: 0,
                                                        latitude: model.latitude,
                                                        longitude: model.longitude,
                                                        distanceMeters: distM,
                                                        modelId: model.id,
                                                        landmarkSlug: model.isLandmark ? model.id : nil)
                        )
                    }
                }
            }
        }

        // 1d. Procedural buildings (tile AABB pick spans, lifted by cached upperLiftM).
        for (tileKey, tile) in buildingTiles {
            let latRad = tile.tileLat * .pi / 180.0
            let lngRad = tile.tileLng * .pi / 180.0
            let originXY = ImmersiveMapProjection.flatWorldPosition(
                latitude: latRad,
                longitude: lngRad,
                flatRenderPan: frameState.flatRenderPan,
                renderMapSize: frameState.renderMapSize
            )
            let upm = worldUnitsPerMeter(lat: tile.tileLat)
            let cachedUpperLifts = frameState.buildingUpperLiftsByTile[tileKey]
            let cosLat = max(cos(latRad), 0.01)

            for (spanIndex, span) in tile.buildingPickSpans.enumerated() {
                let liftWorldZ: Float
                if reliefActive {
                    if let cachedUpperLifts, spanIndex < cachedUpperLifts.count {
                        liftWorldZ = (cachedUpperLifts[spanIndex] - frameState.reliefDatumMetres) * reliefWorldPerM
                    } else {
                        let bLat = tile.tileLat + Double(span.centroidMeters.y) / 111_320.0
                        let bLng = tile.tileLng + Double(span.centroidMeters.x) / (111_320.0 * cosLat)
                        if let sampled = elevationSampler?(bLng, bLat) {
                            liftWorldZ = (Float(sampled) - frameState.reliefDatumMetres) * reliefWorldPerM
                        } else {
                            liftWorldZ = 0
                        }
                    }
                } else {
                    liftWorldZ = 0
                }
                // Local (+X east, +Y up, +Z north) -> World (+X east, +Y north, +Z up),
                // local heights scaled uniformly by `upm` (`tile_u`) plus world-Z terrain lift.
                let minW = SIMD3<Float>(
                    originXY.x + span.minMeters.x * upm,
                    originXY.y + span.minMeters.z * upm,
                    liftWorldZ + span.minMeters.y * upm
                )
                let maxW = SIMD3<Float>(
                    originXY.x + span.maxMeters.x * upm,
                    originXY.y + span.maxMeters.z * upm,
                    liftWorldZ + span.maxMeters.y * upm
                )
                let lo = simd_min(minW, maxW)
                let hi = simd_max(minW, maxW)
                if let t = intersectRayAABB(origin: ro, direction: rd, minBounds: lo, maxBounds: hi),
                   t.isFinite, t > 0 {
                    let distM = t / max(upm, 1e-9)
                    let bLat = tile.tileLat + Double(span.centroidMeters.y) / 111_320.0
                    let bLng = tile.tileLng + Double(span.centroidMeters.x) / (111_320.0 * cosLat)
                    considerSolidHit(
                        t: t,
                        result: .proceduralBuilding(tileKey: tileKey,
                                                    osmId: span.osmId,
                                                    seed: span.seed,
                                                    latitude: bLat,
                                                    longitude: bLng,
                                                    distanceMeters: distM,
                                                    modelId: nil,
                                                    landmarkSlug: nil)
                    )
                }
            }
        }
        if let bestSolid {
            return bestSolid.result
        }

        // 2. Water tiles (checked only if no 3D solid hit).
        if abs(rd.z) > 1e-6 {
            let tPlane = -ro.z / rd.z
            if tPlane >= 0 {
                let hitWorld = ro + rd * tPlane
                let geo = geoCoordinate(fromFlatWorldXY: SIMD2<Float>(hitWorld.x, hitWorld.y),
                                        flatRenderPan: frameState.flatRenderPan,
                                        renderMapSize: frameState.renderMapSize)
                for (tileKey, water) in waterTiles {
                    let upm = worldUnitsPerMeter(lat: water.originLat)
                    let originXY = ImmersiveMapProjection.flatWorldPosition(
                        latitude: water.originLat * .pi / 180.0,
                        longitude: water.originLng * .pi / 180.0,
                        flatRenderPan: frameState.flatRenderPan,
                        renderMapSize: frameState.renderMapSize
                    )
                    if let bounds = computeWaterLocalBounds(water.vertices) {
                        let minW = SIMD3<Float>(originXY.x + bounds.min.x * upm,
                                                originXY.y + bounds.min.z * upm,
                                                -100 * upm)
                        let maxW = SIMD3<Float>(originXY.x + bounds.max.x * upm,
                                                originXY.y + bounds.max.z * upm,
                                                100 * upm)
                        let lo = simd_min(minW, maxW)
                        let hi = simd_max(minW, maxW)
                        if hitWorld.x >= lo.x && hitWorld.x <= hi.x && hitWorld.y >= lo.y && hitWorld.y <= hi.y {
                            let distM = tPlane / max(upm, 1e-9)
                            return .water(tileKey: tileKey,
                                          bodyTypes: water.bodyTypes,
                                          latitude: geo.latitude,
                                          longitude: geo.longitude,
                                          distanceMeters: distM)
                        }
                    }
                }
            }
        }

        // 3. Engine scene models.
        if let modelHit = sceneModelHitTester?(viewPoint, viewportSize) {
            return .sceneModel(id: modelHit.id,
                               latitude: modelHit.coordinate.latitude,
                               longitude: modelHit.coordinate.longitude)
        }

        // 4. Ground plane intersection + terrain elevation query.
        if abs(rd.z) > 1e-6 {
            let tGround = -ro.z / rd.z
            if tGround >= 0 {
                let hit = ro + rd * tGround
                let geo = geoCoordinate(fromFlatWorldXY: SIMD2<Float>(hit.x, hit.y),
                                        flatRenderPan: frameState.flatRenderPan,
                                        renderMapSize: frameState.renderMapSize)
                let elev = elevationSampler?(geo.longitude, geo.latitude) ?? Double(frameState.reliefDatumMetres)
                return .ground(latitude: geo.latitude,
                               longitude: geo.longitude,
                               elevationMeters: elev)
            }
        }
        return nil
    }

    private static func computeWaterLocalBounds(_ data: Data) -> (min: SIMD3<Float>, max: SIMD3<Float>)? {
        let stride = MemoryLayout<EndureWaterVertex>.stride
        let count = data.count / stride
        guard count > 0 else { return nil }
        var lo = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var hi = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        data.withUnsafeBytes { raw in
            let ptr = raw.bindMemory(to: EndureWaterVertex.self)
            for i in 0..<count {
                let p = SIMD3<Float>(ptr[i].px, ptr[i].py, ptr[i].pz)
                lo = simd_min(lo, p)
                hi = simd_max(hi, p)
            }
        }
        return (lo, hi)
    }
}
