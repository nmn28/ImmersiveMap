// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

import Metal

/// Runtime graph of render subsystems and pass availability providers.
final class RenderGraph {
    private let registry: RenderSubsystemRegistry
    private let availabilityProviders: [any RenderPassAvailabilityProvider]

    init(registry: RenderSubsystemRegistry,
         availabilityProviders: [any RenderPassAvailabilityProvider]) {
        self.registry = registry
        self.availabilityProviders = availabilityProviders
    }

    func passAvailability(settings: ImmersiveMapSettings,
                          renderSurfaceMode: ViewMode) -> RenderPassAvailability {
        var builder = RenderPassAvailabilityBuilder(renderSurfaceMode: renderSurfaceMode)
        for provider in availabilityProviders {
            provider.contributePassAvailability(settings: settings,
                                                builder: &builder)
        }
        return builder.build()
    }

    func update(frameContext: FrameContext) {
        registry.update(frameContext: frameContext)
    }

    func prepareGPU(frameContext: FrameContext) {
        registry.prepareGPU(frameContext: frameContext)
    }

    func encode(layer: RenderLayer,
                encoder: MTLRenderCommandEncoder,
                frameContext: FrameContext) {
        registry.encode(layer: layer,
                        encoder: encoder,
                        frameContext: frameContext)
    }

    func frameCommitted() {
        registry.frameCommitted()
    }

    func handleMemoryWarning() {
        registry.handleMemoryWarning()
    }

    func teardown() {
        registry.teardown()
    }

    func releaseEndureGPUResources() {
        registry.firstSubsystem(ofType: EndureWorldRenderSubsystem.self)?.releaseAllGPUResources()
        registry.firstSubsystem(ofType: EndureRasterOverlaySubsystem.self)?.teardown()
    }

    func endureGpuStats() -> EndureGpuStats? {
        registry.firstSubsystem(ofType: EndureWorldRenderSubsystem.self)?.computeGpuStats()
    }

    func endureRasterOverlayCacheCounters() -> (textureCount: Int, textureBytes: Int) {
        guard let raster = registry.firstSubsystem(ofType: EndureRasterOverlaySubsystem.self) else {
            return (0, 0)
        }
        return (raster.textureCache.count, raster.textureCache.totalGpuBytes)
    }
}
