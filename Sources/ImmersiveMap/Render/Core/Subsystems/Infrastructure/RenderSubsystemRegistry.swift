// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//
//  RenderSubsystemRegistry.swift
//  ImmersiveMap
//

import Metal
import QuartzCore

final class RenderSubsystemRegistry {
    private let subsystems: [any RenderSubsystem]

    init(subsystems: [any RenderSubsystem]) {
        self.subsystems = subsystems
    }

    func update(frameContext: FrameContext) {
        for subsystem in subsystems {
            let start = CACurrentMediaTime()
            subsystem.update(frameContext: frameContext)
            frameContext.diagnostics.recordSubsystem(subsystem.name, duration: CACurrentMediaTime() - start)
        }
    }

    func prepareGPU(frameContext: FrameContext) {
        for subsystem in subsystems {
            let start = CACurrentMediaTime()
            subsystem.prepareGPU(frameContext: frameContext)
            frameContext.diagnostics.recordSubsystem(subsystem.name, duration: CACurrentMediaTime() - start)
        }
    }

    func encode(layer: RenderLayer, encoder: MTLRenderCommandEncoder, frameContext: FrameContext) {
        for subsystem in subsystems {
            subsystem.encode(layer: layer, encoder: encoder, frameContext: frameContext)
        }
    }

    func frameCommitted() {
        for subsystem in subsystems {
            subsystem.frameCommitted()
        }
    }

    func handleMemoryWarning() {
        for subsystem in subsystems {
            subsystem.handleMemoryWarning()
        }
    }

    func teardown() {
        for subsystem in subsystems {
            subsystem.teardown()
        }
    }

    func firstSubsystem<T: RenderSubsystem>(ofType _: T.Type) -> T? {
        for subsystem in subsystems {
            if let matched = subsystem as? T {
                return matched
            }
        }
        return nil
    }
}
