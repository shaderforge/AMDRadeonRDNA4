//
//  RDNA4RayTree.h
//  AMDRadeonRDNA4
//
//  A primitive acceleration structure's tree, as RDNA4MTLDevice.mm's -build: makes it (test/test-ray-tree.cpp walks it on the CPU).
//
#pragma once
#include <algorithm>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <utility>
#include <vector>
#include "rtquery.h"

// The device's own format, which src/gpubundle/helpers/air2amdgpu/rtlib.c traverses and describes: a header, the nodes, the leaves of
// primitives (triangles and boxes) and their data. Built by the CPU, as a command buffer's step: rtPrimitives() writes the vertices (a
// box as its corners lo, hi, lo), rtBuild() splits them by their boxes into a tree of twos, rtWide() makes the card's nodes of eight of
// that, and -build: then turns each triangle into its edges in place.
typedef struct { float lo[3]; uint32_t escape; float hi[3]; uint32_t tris; } RtNode;
typedef struct { float v[9]; uint32_t prim, geom, flags; } RtTri;   // v0, e1, e2 once built (rtlib.c reads them so); flags: rtquery.h's
enum { kRtHeader = kRtNodeBytes, kRtLeaf = 4, kRtLeast = 2 };   // a leaf's primitives; fewer than kRtLeast only where there are no more

// The card's node of up to eight boxes (image_bvh8_intersect_ray; Mesa's radv_gfx12_box_node): numbers as in rtquery.h. A child's box is
// in 4096ths of its parent's extent, a power of two an axis (their exponents in `shape`, the number of children - 1 above them).
typedef struct { uint32_t inner, leaf, parent; float origin[3]; uint32_t shape, turn; uint32_t child[8][3]; } RtBoxes;
static_assert(sizeof(RtBoxes) == kRtNodeBytes);

static uint64_t rtBytes(uint64_t primitives, uint64_t data, uint64_t geometries)
{
	// leaves of kRtLeast or more: at most 64 bytes of them a primitive, or 86 with a third fewer nodes; and a node for each but one
	return kRtHeader + sizeof(RtBoxes) * (primitives + 3) + data + 4 * geometries;
}
static uint64_t rtInstanceBytes(uint64_t instances) { return 16 + 4 * kRtInstanceWords * instances; }

static int gRtAxis;   // ponytail: qsort's axis; builds run one at a time (synchronous commit)
static int rtCompare(const void *a, const void *b)
{
	const RtTri *x = (const RtTri *)a, *y = (const RtTri *)b;
	const float cx = x->v[gRtAxis] + x->v[3 + gRtAxis] + x->v[6 + gRtAxis], cy = y->v[gRtAxis] + y->v[3 + gRtAxis] + y->v[6 + gRtAxis];
	return cx < cy ? -1 : cx > cy;
}

// Half the surface area of a box (the SAH's measure; the factor does not change which split is cheapest).
static float rtArea(const float lo[3], const float hi[3])
{
	const float x = hi[0] - lo[0], y = hi[1] - lo[1], z = hi[2] - lo[2];
	return x * y + y * z + z * x;
}

// Where tris[first, first + count) split by the surface area heuristic over kBins bins of their centres along each axis: the number that
// goes left (they are moved there), or 0 when no bin boundary separates them. The median split this replaced gave Quake's levels loose
// boxes, and MetalQuake's ray-traced world took 3 ms a draw at 5120x2880 (2026-11-24).
static uint32_t rtSplitSah(RtTri *tris, uint32_t first, uint32_t count, const float clo[3], const float chi[3])
{
	enum { kBins = 16 };
	int bestAxis = -1;
	uint32_t bestBin = 0;
	float bestCost = INFINITY;
	for (int a = 0; a < 3; a++) {
		const float extent = chi[a] - clo[a];
		if (!(extent > 0))
			continue;
		struct { uint32_t n; float lo[3], hi[3]; } bin[kBins];
		for (int b = 0; b < kBins; b++) {
			bin[b].n = 0;
			for (int k = 0; k < 3; k++)
				bin[b].lo[k] = INFINITY, bin[b].hi[k] = -INFINITY;
		}
		for (uint32_t i = first; i < first + count; i++) {
			const float c = tris[i].v[a] + tris[i].v[3 + a] + tris[i].v[6 + a];
			const int b = std::min((int)((c - clo[a]) / extent * kBins), kBins - 1);
			bin[b].n++;
			for (int v = 0; v < 3; v++)
				for (int k = 0; k < 3; k++)
					bin[b].lo[k] = fminf(bin[b].lo[k], tris[i].v[3 * v + k]), bin[b].hi[k] = fmaxf(bin[b].hi[k], tris[i].v[3 * v + k]);
		}
		// the right side's cost for each boundary, swept from the right; then the left side's, swept from the left
		float rightCost[kBins];
		uint32_t n = 0;
		float lo[3] = { INFINITY, INFINITY, INFINITY }, hi[3] = { -INFINITY, -INFINITY, -INFINITY };
		for (int b = kBins - 1; b > 0; b--) {
			n += bin[b].n;
			for (int k = 0; k < 3; k++)
				lo[k] = fminf(lo[k], bin[b].lo[k]), hi[k] = fmaxf(hi[k], bin[b].hi[k]);
			rightCost[b] = n ? n * rtArea(lo, hi) : 0;
		}
		n = 0;
		for (int k = 0; k < 3; k++)
			lo[k] = INFINITY, hi[k] = -INFINITY;
		for (int b = 0; b < kBins - 1; b++) {
			n += bin[b].n;
			for (int k = 0; k < 3; k++)
				lo[k] = fminf(lo[k], bin[b].lo[k]), hi[k] = fmaxf(hi[k], bin[b].hi[k]);
			if (n < kRtLeast || count - n < kRtLeast)
				continue;
			const float cost = n * rtArea(lo, hi) + rightCost[b + 1];
			if (cost < bestCost)
				bestCost = cost, bestAxis = a, bestBin = (uint32_t)b;
		}
	}
	if (bestAxis < 0)
		return 0;
	// in place: those in bins 0..bestBin to the front
	const float extent = chi[bestAxis] - clo[bestAxis];
	uint32_t left = first;
	for (uint32_t i = first; i < first + count; i++) {
		const float c = tris[i].v[bestAxis] + tris[i].v[3 + bestAxis] + tris[i].v[6 + bestAxis];
		if ((uint32_t)std::min((int)((c - clo[bestAxis]) / extent * kBins), kBins - 1) <= bestBin) {
			const RtTri t = tris[left];
			tris[left++] = tris[i];
			tris[i] = t;
		}
	}
	return left - first;
}

// The subtree of tris[first, first + count) from nodes[*used] on, depth first; leaves of at most kRtLeaf triangles, split by the surface
// area heuristic (rtSplitSah), or at the median of the widest axis of their centres where no bin boundary separates them or below depth
// 48 (the median keeps the recursion shallow on a secondary thread's stack whatever the geometry).
static void rtBuild(RtTri *tris, uint32_t first, uint32_t count, RtNode *nodes, uint32_t *used, uint32_t depth)
{
	RtNode *n = &nodes[(*used)++];
	float clo[3] = { INFINITY, INFINITY, INFINITY }, chi[3] = { -INFINITY, -INFINITY, -INFINITY };
	for (int a = 0; a < 3; a++) {
		n->lo[a] = INFINITY;
		n->hi[a] = -INFINITY;
	}
	for (uint32_t i = first; i < first + count; i++)
		for (int a = 0; a < 3; a++) {
			const float c = tris[i].v[a] + tris[i].v[3 + a] + tris[i].v[6 + a];
			clo[a] = fminf(clo[a], c);
			chi[a] = fmaxf(chi[a], c);
			for (int k = 0; k < 3; k++) {
				n->lo[a] = fminf(n->lo[a], tris[i].v[3 * k + a]);
				n->hi[a] = fmaxf(n->hi[a], tris[i].v[3 * k + a]);
			}
		}
	if (count <= kRtLeaf) {
		n->tris = first << 4 | count;
		n->escape = *used;
		return;
	}
	uint32_t left = depth < 48 ? rtSplitSah(tris, first, count, clo, chi) : 0;
	if (!left) {
		gRtAxis = chi[1] - clo[1] > chi[0] - clo[0] ? 1 : 0;
		gRtAxis = chi[2] - clo[2] > chi[gRtAxis] - clo[gRtAxis] ? 2 : gRtAxis;
		qsort(tris + first, count, sizeof(RtTri), rtCompare);
		left = count / 2;
	}
	rtBuild(tris, first, left, nodes, used, depth + 1);
	rtBuild(tris, first + left, count - left, nodes, used, depth + 1);
	n->tris = 0;
	n->escape = *used;
}

static uint32_t rtLeafUnits(uint32_t primitives) { return (uint32_t)((primitives * sizeof(RtTri) + kRtNodeBytes - 1) / kRtNodeBytes); }

// rtBuild's tree `two` of `tris` as the card's nodes and leaves in `base`, from kRtHeader on; its end, where the primitives' data goes.
// *used: the number of nodes.
static uint64_t rtWide(const RtNode *two, const RtTri *tris, uint8_t *base, uint32_t *used)
{
	std::vector<std::pair<uint32_t, uint32_t>> todo = { { 0, kRtNone } };   // two's node, its parent's number: the card's nodes in order
	uint32_t leaves = 0;   // (in kRtNodeBytes; the leaves come after all nodes, whose number is known at the end: in `leaf` until then)
	std::vector<std::pair<uint32_t, uint32_t>> put;   // where a leaf goes, two's node
	for (size_t at = 0; at < todo.size(); at++) {
		const auto [root, parent] = todo[at];
		uint32_t kids[8] = { root }, n = 1;
		if (!two[root].tris)   // (a structure of one leaf: a node of it alone)
			for (n = 0; n < 8;) {
				int widest = -1;
				float most = -1;
				for (uint32_t i = 0; i < n; i++)
					if (const float area = rtArea(two[kids[i]].lo, two[kids[i]].hi); !two[kids[i]].tris && !(area <= most))
						widest = (int)i, most = area;
				if (n && widest < 0)
					break;
				const uint32_t split = n ? kids[widest] : root;
				kids[n ? widest : 0] = split + 1;
				n = n ? n : 1;
				kids[n++] = two[split + 1].escape;
			}
		std::stable_sort(kids, kids + n, [&](uint32_t a, uint32_t b) { return !two[a].tris && two[b].tris; });   // (leaves after nodes, as the card counts)
		RtBoxes *b = (RtBoxes *)(base + kRtHeader) + at;
		memset(b, 0, sizeof *b);
		b->inner = (uint32_t)(kRtHeader / 8 + todo.size() * (kRtNodeBytes / 8));
		b->leaf = leaves;
		b->parent = parent;
		b->shape = (n - 1) << 28;
		b->turn = 0x7f;   // (its boxes are along the axes)
		double step[3];
		for (int a = 0; a < 3; a++) {
			// the least power of two the box fits, never so small that 4096ths of it vanish beside the box's place
			const double lo = two[root].lo[a], hi = two[root].hi[a], least = std::max(fabs(lo), fabs(hi)) * 0x1p-20;
			int e;
			frexp(std::max({ hi - lo, least, 0x1p-100 }), &e);
			b->origin[a] = two[root].lo[a];
			b->shape |= (uint32_t)(e + 127) << 8 * a;
			step[a] = ldexp(1, e - 12);
		}
		for (uint32_t i = 0; i < 8; i++) {
			uint32_t *c = b->child[i];
			c[0] = 0xffffffff, c[1] = 0xfff;
			if (i >= n)
				continue;
			const RtNode *k = &two[kids[i]];
			uint32_t lo[3], hi[3];
			for (int a = 0; a < 3; a++) {
				lo[a] = (uint32_t)fmin(fmax(floor(((double)k->lo[a] - b->origin[a]) / step[a]), 0), 4095);
				hi[a] = (uint32_t)fmin(fmax(ceil(((double)k->hi[a] - b->origin[a]) / step[a]) - 1, 0), 4095);
			}
			const uint32_t units = k->tris ? rtLeafUnits(k->tris & 15) : 1;
			c[0] = lo[0] | lo[1] << 12;
			c[1] = lo[2] | hi[0] << 12 | 0xffu << 24;   // (any ray's mask)
			c[2] = hi[1] | hi[2] << 12 | (k->tris ? 0 : kRtBoxNode) << 24 | units << 28;
			if (k->tris)
				put.push_back({ leaves, kids[i] }), leaves += units;
			else
				todo.push_back({ kids[i], (uint32_t)(kRtHeader + at * kRtNodeBytes) / 8 | kRtBoxNode });
		}
	}
	*used = (uint32_t)todo.size();
	const uint64_t first = kRtHeader + (uint64_t)*used * kRtNodeBytes, end = first + (uint64_t)leaves * kRtNodeBytes;
	for (uint32_t i = 0; i < *used; i++) {
		RtBoxes *b = (RtBoxes *)(base + kRtHeader) + i;
		b->leaf = (uint32_t)((first + (uint64_t)b->leaf * kRtNodeBytes) / 8);
	}
	for (const auto &[at, node] : put) {
		RtTri *to = (RtTri *)(base + first + (uint64_t)at * kRtNodeBytes);
		const uint32_t n = two[node].tris & 15;
		memcpy(to, tris + (two[node].tris >> 4), n * sizeof *to);
		to[n - 1].flags |= kRtLast;
		for (uint32_t i = 0; i < n; i++)
			if (to[i].flags >> kRtDataShift)   // its place in the data + 1, now from the structure's start
				to[i].flags += (uint32_t)(end / 16 - 1) << kRtDataShift;
	}
	return end;
}
