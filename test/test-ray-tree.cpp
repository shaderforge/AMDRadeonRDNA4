// The driver's ray tracing tree (src/gpubundle/driver/RDNA4RayTree.h) walked by the shaders' own code (rtlib.c) on the CPU, with the card's box
// test done here: every ray meets what a look at each triangle says, the nearest, any and all of them, and the tree fits the size asked for.
//   make test (Makefile: test-ray-tree)
#include <stdio.h>
#include "RDNA4RayTree.h"

#define address_space(n) unused
typedef unsigned Uint4 __attribute__((ext_vector_type(4)));
typedef unsigned Uint10 __attribute__((ext_vector_type(10)));
typedef float Float3 __attribute__((ext_vector_type(3)));

static unsigned long steps, again;   // nodes tested, and those tested once more on the way back up
static const uint8_t *tree, *treeEnd;

// image_bvh8_intersect_ray on a node of ours: leaves first, then boxes, each the nearest first
static Uint10 cardBoxes(unsigned long base, float far, unsigned char, Float3 o, Float3 d, unsigned node, Uint4, Float3 *, Float3 *)
{
	const uint8_t *at = (const uint8_t *)((base + (node & ~7u)) << 3);
	if ((node & 7) != kRtBoxNode || at < tree + kRtHeader || at + kRtNodeBytes > treeEnd || (at - tree) % kRtNodeBytes)
		printf("no node: %x\n", node), abort();
	const RtBoxes *b = (const RtBoxes *)at;
	struct Met { bool box; float near; unsigned node; } met[8];
	unsigned n = 0, inner = b->inner, leaf = b->leaf;
	steps++;
	for (unsigned i = 0; i <= b->shape >> 28; i++) {
		const uint32_t *c = b->child[i];
		const uint32_t q[6] = { c[0] & 0xfff, c[0] >> 12 & 0xfff, c[1] & 0xfff, c[1] >> 12 & 0xfff, c[2] & 0xfff, c[2] >> 12 & 0xfff }, type = c[2] >> 24 & 15;
		unsigned &next = type == kRtBoxNode ? inner : leaf;
		const unsigned id = next | type;
		next += (c[2] >> 28) * (kRtNodeBytes / 8);
		double near = 0, till = far;
		for (int a = 0; a < 3; a++) {
			const double step = ldexp(1, (int)(b->shape >> 8 * a & 0xff) - 127 - 12), lo = b->origin[a] + q[a] * step, hi = b->origin[a] + (q[3 + a] + 1) * step;
			if (d[a] == 0) {
				if (o[a] < lo || o[a] > hi)
					near = INFINITY;
				continue;
			}
			const double x = (lo - o[a]) / d[a], y = (hi - o[a]) / d[a];
			near = fmax(near, fmin(x, y)), till = fmin(till, fmax(x, y));
		}
		if (near <= till)
			met[n++] = { type == kRtBoxNode, (float)near, id };
	}
	std::stable_sort(met, met + n, [](const Met &x, const Met &y) { return x.box != y.box ? y.box : x.near < y.near; });
	Uint10 r;
	for (unsigned i = 0; i < 10; i++)
		r[i] = i < n ? met[i].node : kRtNone;
	return r;
}
#define __builtin_amdgcn_image_bvh8_intersect_ray cardBoxes
#include "rtlib.c"

static float rnd(float lo, float hi) { return lo + (hi - lo) * (float)drand48(); }

int main()
{
	int cases = 0, wrong = 0;
	srand48(7);
	const uint32_t counts[] = { 0, 1, 2, 3, 4, 5, 6, 7, 9, 17, 100, 1000, 20000 };
	for (int scene = 0; scene < 6; scene++)
		for (uint32_t count : counts) {
			// scattered; a sheet (flat); all in one place; far from the origin; long needles; many alike
			std::vector<RtTri> tris(count);
			for (uint32_t i = 0; i < count; i++) {
				RtTri &t = tris[i];
				float c[3] = { rnd(-1, 1), scene == 1 ? 0 : rnd(-1, 1), rnd(-1, 1) };
				const float size = scene == 4 ? 1.5f : count > 100 ? 0.05f : 0.5f;
				for (int v = 0; v < 3; v++)
					for (int a = 0; a < 3; a++)
						t.v[3 * v + a] = (scene == 2 || (scene == 5 && i % 3) ? 0.1f : c[a]) + (scene == 1 && a == 1 ? 0 : scene == 4 && a ? rnd(-0.01f, 0.01f) : rnd(-size, size)) + (scene == 3 ? 5000 : 0);
				t.prim = i, t.geom = i % 5, t.flags = (i % 7 ? 0 : 1) | (i % 2 ? 0 : (i + 1) << kRtDataShift);
			}
			std::vector<RtTri> all = tris;
			for (RtTri &t : all)
				for (int k = 0; k < 6; k++)
					t.v[3 + k] -= t.v[k % 3];
			const uint64_t room = rtBytes(count, 16 * count, 5);
			void *memory = nullptr;
			posix_memalign(&memory, 4096, room);
			uint32_t *head = (uint32_t *)memory, used = 0;
			memset(memory, 0xaa, room);
			std::vector<RtNode> two(2 * (size_t)count + 1);
			if (count)
				rtBuild(tris.data(), 0, count, two.data(), &used, 0);
			for (RtTri &t : tris)
				for (int k = 0; k < 6; k++)
					t.v[3 + k] -= t.v[k % 3];
			used = 0;
			const uint64_t data = count ? rtWide(two.data(), tris.data(), (uint8_t *)memory, &used) : kRtHeader;
			head[0] = kRtMagic, head[1] = used;
			tree = (const uint8_t *)memory, treeEnd = tree + kRtHeader + used * (size_t)kRtNodeBytes;
			cases++;
			if (data + 16 * count + 4 * 5 > room)
				wrong++, printf("scene %d, %u triangles: %llu bytes, asked for %llu\n", scene, count, data + 16 * count + 20, room);

			for (int i = 0; i < (count > 1000 ? 200 : 600); i++) {
				float o[3], d[3];
				for (int a = 0; a < 3; a++)
					o[a] = rnd(-2, 2) + (scene == 3 ? 5000 : 0), d[a] = i % 5 == a ? 0 : rnd(-1, 1);
				if (count && i % 3)   // at one of them
					for (int a = 0; a < 3; a++) {
						const RtTri &t = all[lrand48() % count];
						d[a] = i % 5 == a ? 0 : t.v[a] + 0.3f * (t.v[3 + a] + t.v[6 + a]) - o[a];
					}
				if (i % 11 == 0)
					d[0] = d[2] = 0, d[1] = 1;
				const float tmin = i % 4 ? 0 : 0.2f, tmax = i % 4 == 1 ? 1 : INFINITY;
				const Ray ray = { o[0], o[1], o[2], d[0], d[1], d[2] };
				if (!isRay(ray, tmin, tmax))
					continue;
				std::vector<uint32_t> meets;
				float nearest = INFINITY;
				for (const RtTri &t : all) {
					const float4 a0 = { t.v[0], t.v[1], t.v[2], t.v[3] }, a1 = { t.v[4], t.v[5], t.v[6], t.v[7] }, a2 = { t.v[8], 0, 0, 0 };
					if (const Tri m = triangle(ray, a0, a1, a2, tmin, tmax); m.det != 0)
						meets.push_back(t.prim), nearest = fminf(nearest, m.d);
				}
				cases += 3;
				const float16 h = rdna4_rt_intersect(o[0], o[1], o[2], d[0], d[1], d[2], tmin, tmax, head, 0, ~0u);
				const uint32_t hit = word(h[2]);
				const uint64_t place = (uint64_t)word(h[10]) << 32 | word(h[9]);
				if ((word(h[0]) == 1) != !meets.empty() || (!meets.empty() && (fabsf(h[1] - nearest) > 1e-5f * nearest || !std::count(meets.begin(), meets.end(), hit) || word(h[3]) != hit % 5 || place != (hit % 2 ? 0 : (uint64_t)memory + data + 16 * hit))))
					wrong++, printf("scene %d, %u triangles, ray %d: the nearest at %g, not %g\n", scene, count, i, h[1], nearest);
				if ((word(rdna4_rt_intersect(o[0], o[1], o[2], d[0], d[1], d[2], tmin, tmax, head, kRtAny, ~0u)[0]) == 1) != !meets.empty())
					wrong++, printf("scene %d, %u triangles, ray %d: any\n", scene, count, i);
				// a query that takes none is asked about each once, wherever the walk had to go back up
				RtQuery q;
				std::vector<uint32_t> asked;
				const unsigned long from = steps;
				rdna4_rq_reset(&q, o[0], o[1], o[2], d[0], d[1], d[2], tmin, tmax, head, 2u << kRtForcedShift, ~0u);
				while (rdna4_rq_next(&q) && asked.size() <= count)
					asked.push_back(q.candidate.primitive);
				again += steps - from > used ? steps - from - used : 0;
				std::sort(asked.begin(), asked.end());
				if (asked != meets)
					wrong++, printf("scene %d, %u triangles, ray %d: asked about %zu, not %zu\n", scene, count, i, asked.size(), meets.size());
				if (wrong > 20)
					return 1;
			}
			free(memory);
		}
	if (!again)   // (scene 2's rays meet everything: more than the stack holds)
		wrong++, printf("no walk went back up: the way through the parents is not tested\n");
	printf("test-ray-tree: %d of %d cases wrong\n", wrong, cases);
	return wrong != 0;
}
