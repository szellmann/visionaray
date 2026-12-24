// This file is distributed under the MIT license.
// See the LICENSE file for details.

#pragma once

#ifndef VSNRAY_TEXTURE_DETAIL_FILTER_LINEAR_H
#define VSNRAY_TEXTURE_DETAIL_FILTER_LINEAR_H 1

#include <visionaray/math/detail/math.h>
#include <visionaray/math/vector.h>

#include "common.h"

namespace visionaray
{
namespace detail
{

//-------------------------------------------------------------------------------------------------
// 1D
//

template <
    typename ReturnT,
    typename InternalT,
    typename Tex,
    typename FloatT
    >
VSNRAY_FUNC
inline ReturnT linear(
        ReturnT           /* */,
        InternalT         /* */,
        Tex const&        tex,
        vector<1, FloatT> coord
        )
{
    using F = FloatT;
    auto texsize = tex.size();
    vector<1, F> texsizef(F((float)texsize[0]));

    // Round down first, mirroring expects texel positions; the offsets make
    // up for limited precision
    auto x = coord * texsizef - FloatT(0.5);
    auto x0 = floor(x);

    auto coord1 = tex.remap_texture_coordinate((x0 + FloatT(0.25)) / texsizef);
    auto coord2 = tex.remap_texture_coordinate((x0 + FloatT(1.25)) / texsizef);

    auto lo = convert_to_int(round(coord1 * texsizef));
    auto hi = convert_to_int(round(coord2 * texsizef));

    InternalT samples[2] = {
        InternalT(tex.value(ReturnT{}, lo[0])),
        InternalT(tex.value(ReturnT{}, hi[0]))
        };

    auto u = x[0] - x0[0];

    return ReturnT(lerp_r(samples[0], samples[1], u));
}


//-------------------------------------------------------------------------------------------------
// 2D
//

template <
    typename ReturnT,
    typename InternalT,
    typename Tex,
    typename FloatT
    >
VSNRAY_FUNC
inline ReturnT linear(
        ReturnT                  /* */,
        InternalT                /* */,
        Tex const&               tex,
        vector<2, FloatT> const& coord
        )
{
    using F = FloatT;
    auto texsize = tex.size();
    vector<2, F> texsizef(F((float)texsize[0]), F((float)texsize[1]));

    // Round down first, mirroring expects texel positions; the offsets make
    // up for limited precision
    auto x = coord * texsizef - FloatT(0.5);
    auto x0 = floor(x);

    auto coord1 = tex.remap_texture_coordinate((x0 + FloatT(0.25)) / texsizef);
    auto coord2 = tex.remap_texture_coordinate((x0 + FloatT(1.25)) / texsizef);

    auto lo = convert_to_int(round(coord1 * texsizef));
    auto hi = convert_to_int(round(coord2 * texsizef));

    InternalT samples[4] = {
        InternalT(tex.value(ReturnT{}, lo.x, lo.y)),
        InternalT(tex.value(ReturnT{}, hi.x, lo.y)),
        InternalT(tex.value(ReturnT{}, lo.x, hi.y)),
        InternalT(tex.value(ReturnT{}, hi.x, hi.y))
        };


    auto uv = x - x0;

    auto p1 = lerp_r(samples[0], samples[1], uv[0]);
    auto p2 = lerp_r(samples[2], samples[3], uv[0]);

    return ReturnT(lerp_r(p1, p2, uv[1]));
}


//-------------------------------------------------------------------------------------------------
// 3D
//

template <
    typename ReturnT,
    typename InternalT,
    typename Tex,
    typename FloatT
    >
VSNRAY_FUNC
inline ReturnT linear(
        ReturnT                  /* */,
        InternalT                /* */,
        Tex const&               tex,
        vector<3, FloatT> const& coord
        )
{
    using F = FloatT;
    auto texsize = tex.size();
    vector<3, F> texsizef(F((float)texsize[0]), F((float)texsize[1]), F((float)texsize[2]));

    // Round down first, mirroring expects texel positions; the offsets make
    // up for limited precision
    auto x = coord * texsizef - FloatT(0.5);
    auto x0 = floor(x);

    auto coord1 = tex.remap_texture_coordinate((x0 + FloatT(0.25)) / texsizef);
    auto coord2 = tex.remap_texture_coordinate((x0 + FloatT(1.25)) / texsizef);

    auto lo = convert_to_int(round(coord1 * texsizef));
    auto hi = convert_to_int(round(coord2 * texsizef));

    InternalT samples[8] = {
        InternalT(tex.value(ReturnT{}, lo.x, lo.y, lo.z)),
        InternalT(tex.value(ReturnT{}, hi.x, lo.y, lo.z)),
        InternalT(tex.value(ReturnT{}, lo.x, hi.y, lo.z)),
        InternalT(tex.value(ReturnT{}, hi.x, hi.y, lo.z)),
        InternalT(tex.value(ReturnT{}, lo.x, lo.y, hi.z)),
        InternalT(tex.value(ReturnT{}, hi.x, lo.y, hi.z)),
        InternalT(tex.value(ReturnT{}, lo.x, hi.y, hi.z)),
        InternalT(tex.value(ReturnT{}, hi.x, hi.y, hi.z))
        };


    auto uvw = x - x0;

    auto p1  = lerp_r(samples[0], samples[1], uvw[0]);
    auto p2  = lerp_r(samples[2], samples[3], uvw[0]);
    auto p3  = lerp_r(samples[4], samples[5], uvw[0]);
    auto p4  = lerp_r(samples[6], samples[7], uvw[0]);

    auto p12 = lerp_r(p1, p2, uvw[1]);
    auto p34 = lerp_r(p3, p4, uvw[1]);

    return ReturnT(lerp_r(p12, p34, uvw[2]));
}

} // detail
} // visionaray

#endif // VSNRAY_TEXTURE_DETAIL_FILTER_LINEAR_H
