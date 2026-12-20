#!/usr/bin/env bash
# Host tests of the translator (tools/metal/m3/air2amdgpu.cpp): no GPU, no Metal toolchain.
#
#   tools/metal/m3/test.sh [translator]     default Build/m3/x86_64/air2amdgpu (make metal-helper, or LLVM_X86=... build.sh helper)
#
# Each tools/metal/m3/tests/*.ll is a hand-written, AIR-shaped function (the calls and metadata as Apple's Metal compiler writes them, its
# signatures taken from the AIR the bundle is given; no Apple code) with these comment lines:
#   ; FUNCTION: <name>        the function to translate (default k)
#   ; ARGS: <arguments>       extra arguments for the translator, word-split (e.g. "--fc NAME=***"; default none)
#   ; ENV: <KEY=***>          environment variables set for the translator, word-split (e.g. "AIR2AMDGPU_WMMA=1"; default none)
#   ; EXPECT: <regex>         must be in the gfx1201 assembly (AIR2AMDGPU_ASM), one line each, grep -E
#   ; NOT: <regex>            must not be in it
#   ; LOOPSHUFFLES: <n>       at most n ds_bpermute in single-block loops of the assembly (a block that branches back to its own label)
#   ; ERROR: <regex>          the translation must fail with this message instead
# Prints one line per test and exits non-zero if any failed.
set -u
cd "$(dirname "$0")/../../.."
T=${1:-Build/m3/x86_64/air2amdgpu}
[ -x "$T" ] || { echo "test.sh: no translator at $T (make metal-helper)" >&2; exit 2; }
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
pass=0 bad=0
for f in tools/metal/m3/tests/*.ll; do
	n=$(basename "$f" .ll)
	fn=$(sed -n 's/^; FUNCTION: *//p' "$f" | head -1)
	fn=${fn:-k}
	args=$(sed -n 's/^; ARGS: *//p' "$f" | head -1)
	why=""
	envs=$(sed -n 's/^; ENV: *//p' "$f")
	AIR2AMDGPU_ASM="$tmp/$n.s" env $envs "$T" $args "$f" "$fn" "$tmp/$n.o" > "$tmp/$n.msg" 2>&1
	rc=$?
	err=$(sed -n 's/^; ERROR: *//p' "$f")
	if [ -n "$err" ]; then
		[ $rc -ne 0 ] || why="translated, but should fail with: $err"
		[ -n "$why" ] || grep -Eq -- "$err" "$tmp/$n.msg" || why="failed otherwise: $(head -c 200 "$tmp/$n.msg")"
	elif [ $rc -ne 0 ]; then
		why="not translated: $(head -c 300 "$tmp/$n.msg")"
	else
		while IFS= read -r re; do
			grep -Eq -- "$re" "$tmp/$n.s" || why="$why [missing: $re]"
		done < <(sed -n 's/^; EXPECT: *//p' "$f")
		while IFS= read -r re; do
			! grep -Eq -- "$re" "$tmp/$n.s" || why="$why [present: $re]"
		done < <(sed -n 's/^; NOT: *//p' "$f")
		ls=$(sed -n 's/^; LOOPSHUFFLES: *//p' "$f" | head -1)
		if [ -n "$ls" ]; then
			got=$(awk '/^\.?[A-Za-z0-9_$]+:/ { flush(); lab = $1; sub(/:$/, "", lab); cnt = 0; loop = 0; next }
				/ds_bpermute/ { cnt++ }
				/s_(cbranch_[a-z0-9]+|branch)[ \t]/ { if ($2 == lab) loop = 1 }
				function flush() { if (loop) total += cnt }
				END { flush(); print total + 0 }' "$tmp/$n.s")
			[ "$got" -le "$ls" ] || why="$why [$got ds_bpermute in loops, at most $ls]"
		fi
	fi
	if [ -z "$why" ]; then
		echo "ok   $n"
		pass=$((pass + 1))
	else
		echo "FAIL $n:$why"
		[ -n "${KEEP:-}" ] && cp "$tmp/$n.s" "$tmp/$n.msg" "$KEEP/" 2>/dev/null
		bad=$((bad + 1))
	fi
done
echo "test.sh: $pass passed, $bad failed"
[ $bad -eq 0 ]
