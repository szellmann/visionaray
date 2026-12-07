// This file is distributed under the MIT license.
// See the LICENSE file for details.

#pragma once

#ifndef VSNRAY_DETAIL_BVH_BUILD_TOP_DOWN_H
#define VSNRAY_DETAIL_BVH_BUILD_TOP_DOWN_H 1

#include <algorithm>
#include <cassert>
#include <type_traits>

#include <visionaray/aligned_vector.h>

#include "../algorithm.h"

namespace visionaray
{
namespace detail
{

//--------------------------------------------------------------------------------------------------
// build_top_down_impl
//

template <typename Nodes, typename Indices, typename Builder, typename LeafInfo, typename Data>
inline void build_top_down_impl(
        int             index,
        Nodes&          nodes,
        Indices&        indices,
        Builder&        builder,
        LeafInfo const& leaf,
        Data const&     data,
        int             max_allowed_leaf_size,
        int             leaf_threshold
        )
{
    typename Builder::leaf_infos childs;

    auto split = builder.split(childs, leaf, data, max_allowed_leaf_size, leaf_threshold);

    if (split.do_split)
    {
        auto first_child_index = static_cast<int>(nodes.size());

        nodes[index].set_inner(leaf.prim_bounds, first_child_index, split.axis, split.sign);

        nodes.emplace_back();
        nodes.emplace_back();

        // Construct right subtree
        build_top_down_impl(
                first_child_index + 1,
                nodes,
                indices,
                builder,
                childs[1],
                data,
                max_allowed_leaf_size,
                leaf_threshold
                );

        // Construct left subtree
        build_top_down_impl(
                first_child_index + 0,
                nodes,
                indices,
                builder,
                childs[0],
                data,
                max_allowed_leaf_size,
                leaf_threshold
                );
    }
    else
    {
        auto first = static_cast<int>(indices.size());
        auto count = builder.insert_indices(indices, leaf);

        nodes[index].set_leaf(leaf.prim_bounds, first, count);
    }
}


//--------------------------------------------------------------------------------------------------
// build_top_down
//

template <typename Tree, typename Builder, typename Root, typename I>
inline void build_top_down_work(
        Tree&          tree,
        Builder&       builder,
        Root           root,
        I              first,
        I              /*last*/,
        int            max_allowed_leaf_size,
        int            leaf_threshold,
        std::true_type /*is_index_bvh*/
        )
{
    build_top_down_impl(
            0, // root node index
            tree.nodes(),
            tree.indices(),
            builder,
            root,
            first, // primitive data
            max_allowed_leaf_size,
            leaf_threshold
            );
}

template <typename Tree, typename Builder, typename Root, typename I>
inline void build_top_down_work(
        Tree&           tree,
        Builder&        builder,
        Root            root,
        I               first,
        I               /*last*/,
        int             max_allowed_leaf_size,
        int             leaf_threshold,
        std::false_type /*is_index_bvh*/
        )
{
    // TODO:
    // Maybe rewrite the builder to directly shuffle the primitives?!?!

    aligned_vector<unsigned> indices;

    build_top_down_impl(
            0, // root node index
            tree.nodes(),
            indices,
            builder,
            root,
            first, // primitive data
            max_allowed_leaf_size,
            leaf_threshold
            );

    // Build new index vector, ordered by indices
    // NOTE: SBVH builder may generate additional primitive references
    using P = typename Tree::primitive_type;
    aligned_vector<P> primitives(indices.size());

    for (size_t i = 0; i < indices.size(); ++i)
    {
        primitives[i] = tree.primitives()[indices[i]];
    }

    if constexpr (std::is_same_v<decltype(primitives), decltype(tree.primitives())>)
    {
        tree.primitives() = std::move(primitives);
    }
    else
    {
        // Most likely cause that we got here is that allocators differ
        // Create deep copy instead:
        tree.primitives().resize(primitives.size());
        for (size_t i = 0; i < primitives.size(); ++i)
        {
            tree.primitives()[i] = primitives[i];
        }
    }
}

template <typename Tree, typename Builder, typename I>
inline void build_top_down(
        Tree& tree,
        Builder& builder,
        I first,
        I last,
        int max_allowed_leaf_size = -1,
        int leaf_threshold = -1
        )
{
    if (max_allowed_leaf_size <= 0)
    {
        max_allowed_leaf_size = 4;
    }

    if (leaf_threshold <= 0)
    {
        leaf_threshold = 4;
    }

    if (leaf_threshold > max_allowed_leaf_size)
    {
        // TODO: warn?!
        leaf_threshold = max_allowed_leaf_size;
    }

    // Precompute primitive data needed by the builder

    auto root = builder.init(first, last);

    // Preallocate memory
    // Guess number of nodes...

    auto count = std::distance(first, last);

    tree.clear(2 * (count / leaf_threshold));

    // Build the tree

    // Create root node
    tree.nodes().emplace_back();

    build_top_down_work(
        tree,
        builder,
        root,
        first,
        last,
        max_allowed_leaf_size,
        leaf_threshold,
        is_index_bvh<Tree>()
        );
}

} // detail
} // visionaray

#endif // VSNRAY_DETAIL_BVH_BUILD_TOP_DOWN_H
