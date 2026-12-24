// This file is distributed under the MIT license.
// See the LICENSE file for details.

#pragma once

#ifndef VSNRAY_TEXTURE_DETAIL_FILTER_NEAREST_H
#define VSNRAY_TEXTURE_DETAIL_FILTER_NEAREST_H 1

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
inline ReturnT nearest(
        ReturnT           /* */,
        InternalT         /* */,
        Tex const&        tex,
        vector<1, FloatT> coord
        )
{
    using F = FloatT;
    auto texsize = tex.size();
    vector<1, F> texsizef(F((float)texsize[0]));

    // Round down first, mirroring expects texel positions; the offset makes
    // up for limited precision
    coord = tex.remap_texture_coordinate((floor(coord * texsizef) + FloatT(0.25)) / texsizef);

    auto lo = convert_to_int(round(coord * texsizef));

    return tex.value(ReturnT{}, lo[0]);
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
inline ReturnT nearest(
        ReturnT           /* */,
        InternalT         /* */,
        Tex const&        tex,
        vector<2, FloatT> coord
        )
{
    using F = FloatT;
    auto texsize = tex.size();
    vector<2, F> texsizef(F((float)texsize[0]), F((float)texsize[1]));

    // Round down first, mirroring expects texel positions; the offset makes
    // up for limited precision
    coord = tex.remap_texture_coordinate((floor(coord * texsizef) + FloatT(0.25)) / texsizef);

    auto lo = convert_to_int(round(coord * texsizef));

    return tex.value(ReturnT{}, lo[0], lo[1]);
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
inline ReturnT nearest(
        ReturnT           /* */,
        InternalT         /* */,
        Tex const&        tex,
        vector<3, FloatT> coord
        )
{
    using F = FloatT;
    auto texsize = tex.size();
    vector<3, F> texsizef(F((float)texsize[0]), F((float)texsize[1]), F((float)texsize[2]));

    // Round down first, mirroring expects texel positions; the offset makes
    // up for limited precision
    coord = tex.remap_texture_coordinate((floor(coord * texsizef) + FloatT(0.25)) / texsizef);

    auto lo = convert_to_int(round(coord * texsizef));

    return tex.value(ReturnT{}, lo[0], lo[1], lo[2]);
}

} // detail
} // visionaray

#endif // VSNRAY_TEXTURE_DETAIL_FILTER_NEAREST_H
