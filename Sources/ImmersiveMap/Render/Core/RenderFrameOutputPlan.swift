// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

enum RenderFrameColorDestination: Equatable {
    case drawable
    case postProcessingInput
}

struct RenderFrameOutputPlan: Equatable {
    let worldColorDestination: RenderFrameColorDestination
    let usesMultisampleResolve: Bool
    let includesPostProcessingPass: Bool

    init(worldColorDestination: RenderFrameColorDestination,
         usesMultisampleResolve: Bool,
         includesPostProcessingPass: Bool? = nil) {
        self.worldColorDestination = worldColorDestination
        self.usesMultisampleResolve = usesMultisampleResolve
        self.includesPostProcessingPass = includesPostProcessingPass ?? (worldColorDestination == .postProcessingInput)
    }
}

enum RenderFrameOutputPlanner {
    static func plan(fxaaEnabled: Bool,
                     endurePostEnabled: Bool = false,
                     renderSampleCount: Int) -> RenderFrameOutputPlan {
        RenderFrameOutputPlan(
            worldColorDestination: (fxaaEnabled || endurePostEnabled) ? .postProcessingInput : .drawable,
            usesMultisampleResolve: renderSampleCount > 1,
            includesPostProcessingPass: fxaaEnabled
        )
    }
}
