#!/usr/bin/env bash
# 用法：bash bench/scripts/fetch_sift1m.sh [--verify-only] [--dir 目录]
set -euo pipefail

dir=datasets/sift1m
verify_only=false
while (($#)); do
    case "$1" in
        --dir) dir=${2:?--dir 需要目录}; shift 2 ;;
        --verify-only) verify_only=true; shift ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done

url=https://huggingface.co/datasets/qbo-odp/sift1m/resolve/main
tmp=
trap 'if [[ -n "$tmp" ]]; then rm -f "$tmp"; fi' EXIT

check_size() {
    local file=$1 expected=$2 actual=missing
    if [[ -f "$file" ]]; then
        actual=$(wc -c < "$file" | tr -d '[:space:]')
    fi
    if [[ "$actual" != "$expected" ]]; then
        echo "$file: expected $expected bytes, got $actual" >&2
        return 1
    fi
    echo "$file: $actual bytes"
}

fetch() {
    local name=$1 expected=$2 file="$dir/$1"
    if [[ ! -f "$file" && "$verify_only" == false ]]; then
        mkdir -p "$dir"
        tmp=$(mktemp "$file.XXXXXX")
        curl --fail --location --show-error --output "$tmp" "$url/$name"
        check_size "$tmp" "$expected"
        mv "$tmp" "$file"
        tmp=
    else
        check_size "$file" "$expected"
    fi
}

fetch sift_base.fvecs 516000000
fetch sift_query.fvecs 5160000
fetch sift_groundtruth.ivecs 4040000
