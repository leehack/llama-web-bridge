import type {
  ImageGenerationErrorCode,
  ImageGenerationUnsupportedReason,
} from '../llama_webgpu_image_bridge.d.ts';
import { keepPublicName } from './public_name.ts';

export class ImageGenerationError extends Error {
  declare readonly code: ImageGenerationErrorCode;
  declare readonly unsupportedReasons: ImageGenerationUnsupportedReason[];

  constructor(
    code: ImageGenerationErrorCode,
    message: string,
    unsupportedReasons: ImageGenerationUnsupportedReason[] = [],
  ) {
    super(message);
    this.name = 'ImageGenerationError';
    this.code = code;
    this.unsupportedReasons = [...unsupportedReasons];
  }
}

keepPublicName(ImageGenerationError, 'ImageGenerationError');

const REASON_TEXT: Record<ImageGenerationUnsupportedReason, string> = {
  WEBGPU_UNAVAILABLE: 'this browser has no WebGPU',
  WEBGPU_ADAPTER_UNAVAILABLE: 'no WebGPU adapter is available',
  SHADER_F16_UNAVAILABLE: 'the WebGPU adapter lacks the shader-f16 feature',
  CROSS_ORIGIN_ISOLATION_REQUIRED: 'the page is not cross-origin isolated',
  WORKER_UNAVAILABLE: 'Web Workers are unavailable',
  OPFS_UNAVAILABLE: 'the origin private file system is unavailable',
};

export function unsupportedError(reasons: ImageGenerationUnsupportedReason[]): ImageGenerationError {
  return new ImageGenerationError(
    'UNSUPPORTED',
    `Image generation is not supported here: ${reasons.map((reason) => REASON_TEXT[reason]).join('; ')}.`,
    reasons,
  );
}
