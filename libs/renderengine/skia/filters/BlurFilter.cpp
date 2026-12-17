/*
 * Copyright 2021 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#define ATRACE_TAG ATRACE_TAG_GRAPHICS
#include "BlurFilter.h"
#include <SkBlendMode.h>
#include <android-base/properties.h>
#include <algorithm>
#include <cstdlib>
#include <SkCanvas.h>
#include <SkPaint.h>
#include <SkRRect.h>
#include <SkRuntimeEffect.h>
#include <SkSize.h>
#include <SkString.h>
#include <SkSurface.h>
#include <SkTileMode.h>
#include <common/ThreadStateCrashLogger.h>
#include <common/trace.h>
#include <log/log.h>

#include "RuntimeEffectManager.h"

namespace android {
namespace renderengine {
namespace skia {

const SkString kEffectSource_BlurFilter_MixEffect(R"(
    uniform shader blurredInput;
    uniform shader originalInput;
    uniform float mixFactor;

    half4 main(float2 xy) {
        return half4(mix(originalInput.eval(xy), blurredInput.eval(xy), mixFactor)).rgb1;
    }
)");

// MikuUI frosted-glass treatment for background blur. Written for MikuUI (Apache-2.0); it is not
// derived from any vendor shader. Steps, all on unpremultiplied colour:
//   1. saturation scale around Rec.709 luma
//   2. pull luma towards a target level (keeps hue/chroma, lifts darks, tames brights)
//   3. limit the peak channel (= HSV value) into [valueMin, valueMax] by uniform scaling
//   4. small triangular dither from two R2 low-discrepancy samples to hide 8-bit banding
const SkString kEffectSource_BlurFilter_GlassEffect(R"(
    uniform shader glassInput;
    uniform float strength;
    uniform float saturation;
    uniform float lumaTarget;
    uniform float lumaPull;
    uniform float valueMin;
    uniform float valueMax;
    uniform float ditherAmp;

    half4 main(float2 xy) {
        half4 src = glassInput.eval(xy);
        float a = max(float(src.a), 0.0001);
        float3 c = float3(src.rgb) / a;

        float y = dot(c, float3(0.2126, 0.7152, 0.0722));
        float3 g = mix(float3(y), c, saturation);
        g += (lumaTarget - y) * lumaPull;
        g = max(g, float3(0.0));

        float peak = max(max(g.r, g.g), g.b);
        float limited = max(peak, valueMin);
        if (valueMax < 1.0) {
            limited = min(limited, valueMax);
        }
        g = (peak > 0.0001) ? g * (limited / peak) : float3(limited);

        float2 p = floor(xy);
        float r1 = fract(dot(p, float2(0.7548776662, 0.5698402910)));
        float r2 = fract(dot(p + float2(37.0, 17.0), float2(0.5698402910, 0.7548776662)));
        g += (r1 + r2 - 1.0) * ditherAmp;

        c = mix(c, max(g, float3(0.0)), strength);
        return half4(half3(c * a), src.a);
    }
)");

static float readGlassFloat(const char* name, float fallback, float lo, float hi) {
    const std::string value = android::base::GetProperty(name, "");
    if (value.empty()) return fallback;
    char* end = nullptr;
    const float parsed = std::strtof(value.c_str(), &end);
    if (end == value.c_str()) return fallback;
    return std::clamp(parsed, lo, hi);
}

BlurFilter::GlassParams BlurFilter::loadGlassParams() {
    GlassParams p;
    p.enabled = android::base::GetBoolProperty("debug.renderengine.glass.enable", p.enabled);
    p.saturation = readGlassFloat("debug.renderengine.glass.saturation", p.saturation, 0.0f, 2.0f);
    p.lumaTarget = readGlassFloat("debug.renderengine.glass.luma_target", p.lumaTarget, 0.0f, 1.0f);
    p.lumaPull = readGlassFloat("debug.renderengine.glass.luma_pull", p.lumaPull, 0.0f, 1.0f);
    p.valueMin = readGlassFloat("debug.renderengine.glass.value_min", p.valueMin, 0.0f, 1.0f);
    p.valueMax = readGlassFloat("debug.renderengine.glass.value_max", p.valueMax, 0.0f, 1.0f);
    p.dither = readGlassFloat("debug.renderengine.glass.dither", p.dither, 0.0f, 0.05f);
    if (p.valueMin > p.valueMax) p.valueMin = p.valueMax;
    ALOGI("MikuGlass: enabled=%d sat=%.3f lumaTarget=%.3f lumaPull=%.3f value=[%.3f,%.3f] "
          "dither=%.4f",
          p.enabled, p.saturation, p.lumaTarget, p.lumaPull, p.valueMin, p.valueMax, p.dither);
    return p;
}

sk_sp<SkShader> BlurFilter::applyGlass(sk_sp<SkShader> input, float strength) const {
    if (!mGlass.enabled || !mGlassEffect || !input || strength <= 0.0f) {
        return input;
    }
    SkRuntimeShaderBuilder builder(mGlassEffect);
    builder.child("glassInput") = std::move(input);
    builder.uniform("strength") = std::min(strength, 1.0f);
    builder.uniform("saturation") = mGlass.saturation;
    builder.uniform("lumaTarget") = mGlass.lumaTarget;
    builder.uniform("lumaPull") = mGlass.lumaPull;
    builder.uniform("valueMin") = mGlass.valueMin;
    builder.uniform("valueMax") = mGlass.valueMax;
    builder.uniform("ditherAmp") = mGlass.dither;
    return builder.makeShader();
}

static SkMatrix getShaderTransform(const SkCanvas* canvas, const SkRect& blurRect,
                                   const float scale, const float zoomScale) {
    // 1. Apply the blur shader matrix, which scales up the blurred surface to its real size
    auto matrix = SkMatrix::Scale(scale, scale);
    // 2. Since the blurred surface has the size of the layer, we align it with the
    // top left corner of the layer position.
    matrix.postConcat(SkMatrix::Translate(blurRect.fLeft, blurRect.fTop));
    // 3. Apply the "zoom" effect as an extra scale + translate around the center of the blur.
    if (zoomScale != 1.0f) {
        matrix.postScale(zoomScale, zoomScale);
        matrix.postTranslate(
                blurRect.width() * (1 - zoomScale) / 2.0f,
                blurRect.height() * (1 - zoomScale) / 2.0f);
    }
    // 4. Finally, apply the inverse canvas matrix. The snapshot made in the BlurFilter is in the
    // original surface orientation. The inverse matrix has to be applied to align the blur
    // surface with the current orientation/position of the canvas.
    SkMatrix drawInverse;
    if (canvas != nullptr && canvas->getTotalMatrix().invert(&drawInverse)) {
        matrix.postConcat(drawInverse);
    }
    return matrix;
}

BlurFilter::BlurFilter(RuntimeEffectManager& effectManager, const float maxCrossFadeRadius)
      : mMaxCrossFadeRadius(maxCrossFadeRadius),
        mMixEffect(effectManager.mKnownEffects[kBlurFilter_MixEffect]),
        mGlass(loadGlassParams()),
        mGlassEffect(effectManager.mKnownEffects[kBlurFilter_GlassEffect]) {}

float BlurFilter::getMaxCrossFadeRadius() const {
    return mMaxCrossFadeRadius;
}

SkPaint BlurFilter::setupBlurPaint(SkCanvas* canvas, const uint32_t blurRadius,
                                   const float zoomScale, const float blurAlpha,
                                   const SkRect& blurRect, sk_sp<SkImage> blurredImage,
                                   sk_sp<SkImage> input) {
    SkPaint paint;
    paint.setAlphaf(blurAlpha);

    auto blurMatrix = getShaderTransform(canvas, blurRect, kInverseInputScale, zoomScale);

    SkSamplingOptions linearSampling(SkFilterMode::kLinear, SkMipmapMode::kNone);
    const auto blurShader = blurredImage->makeShader(SkTileMode::kMirror, SkTileMode::kMirror,
                                                     linearSampling, &blurMatrix);

    if (blurRadius < mMaxCrossFadeRadius) {
        LOG_THREAD_STATE_AND_CRASH_IF(!input);

        // For sampling Skia's API expects the inverse of what logically seems appropriate. In this
        // case you might expect the matrix to simply be the canvas matrix.
        SkMatrix inputMatrix;
        if (!canvas->getTotalMatrix().invert(&inputMatrix)) {
            ALOGE("matrix was unable to be inverted");
        }
        if (zoomScale != 1.0f) {
            inputMatrix.preTranslate(
                    blurRect.width() * (1 - zoomScale) / 2.0f,
                    blurRect.height() * (1 - zoomScale) / 2.0f);
            inputMatrix.preScale(zoomScale, zoomScale);
        }

        SkRuntimeShaderBuilder blurBuilder(mMixEffect);
        blurBuilder.child("blurredInput") = blurShader;
        blurBuilder.child("originalInput") =
                input->makeShader(SkTileMode::kMirror, SkTileMode::kMirror, linearSampling,
                                  inputMatrix);

        blurBuilder.uniform("mixFactor") = blurRadius / mMaxCrossFadeRadius;

        // Fade the glass treatment in together with the blur so tiny radii stay neutral.
        paint.setShader(applyGlass(blurBuilder.makeShader(), blurRadius / mMaxCrossFadeRadius));
    } else {
        paint.setShader(applyGlass(blurShader, 1.0f));
    }

    return paint;
}

void BlurFilter::drawBlurRegion(SkCanvas* canvas, const SkRRect& effectRegion,
                                const uint32_t blurRadius, const float zoomScale,
                                const float blurAlpha, const SkRect& blurRect,
                                sk_sp<SkImage> blurredImage, sk_sp<SkImage> input) {
    SFTRACE_CALL();

    SkPaint paint =
            setupBlurPaint(canvas, blurRadius, zoomScale, blurAlpha, blurRect, blurredImage, input);

    if (effectRegion.isRect()) {
        if (blurAlpha == 1.0f) {
            paint.setBlendMode(SkBlendMode::kSrc);
        }
        canvas->drawRect(effectRegion.rect(), paint);
    } else {
        paint.setAntiAlias(true);
        canvas->drawRRect(effectRegion, paint);
    }
}

void BlurFilter::drawBlurRegion(SkCanvas* canvas, const SkPath& effectRegion,
                                const uint32_t blurRadius, const float zoomScale,
                                const float blurAlpha, const SkRect& blurRect,
                                sk_sp<SkImage> blurredImage, sk_sp<SkImage> input) {
    SFTRACE_CALL();

    SkPaint paint =
            setupBlurPaint(canvas, blurRadius, zoomScale, blurAlpha, blurRect, blurredImage, input);

    paint.setAntiAlias(true);
    canvas->drawPath(effectRegion, paint);
}

} // namespace skia
} // namespace renderengine
} // namespace android
