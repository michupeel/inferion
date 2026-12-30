#!/usr/bin/env python3
"""Analyze Nsight Systems SQLite trace databases for kernel timeline and performance insights.

Extracts:
- Kernel launch counts and execution times
- CUDA graph launches
- Doorbell-related operations (wait_flag_ge, doorbell_publish_res, etc.)
- Timeline gaps and potential bottlenecks
- Outlier detection for wait_flag_ge_kernel

Usage:
    python scripts/analyze-nsys-trace.py <trace.sqlite> [--output-json results.json]
"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Dict, Any


def analyze_kernel_summary(conn: sqlite3.Connection) -> Dict[str, Any]:
    """Extract aggregated kernel execution statistics."""
    cursor = conn.cursor()
    
    query = """
    SELECT 
        s.value as kernel_name,
        COUNT(*) as call_count,
        SUM((k.end - k.start) / 1000000.0) as total_ms,
        AVG((k.end - k.start) / 1000000.0) as avg_ms,
        MIN((k.end - k.start) / 1000000.0) as min_ms,
        MAX((k.end - k.start) / 1000000.0) as max_ms
    FROM CUPTI_ACTIVITY_KIND_KERNEL k
    LEFT JOIN StringIds s ON k.shortName = s.id
    GROUP BY s.value
    ORDER BY total_ms DESC
    LIMIT 50
    """
    
    cursor.execute(query)
    rows = cursor.fetchall()
    
    kernels = []
    for row in rows:
        kernels.append({
            'kernel_name': row[0],
            'call_count': row[1],
            'total_ms': round(row[2], 2),
            'avg_ms': round(row[3], 6),
            'min_ms': round(row[4], 6),
            'max_ms': round(row[5], 6)
        })
    
    return {'top_kernels': kernels}


def analyze_wait_flag_ge_kernel(conn: sqlite3.Connection) -> Dict[str, Any]:
    """Detailed analysis of wait_flag_ge_kernel outliers."""
    cursor = conn.cursor()
    
    query = """
    SELECT 
        k.start,
        k.end,
        (k.end - k.start) / 1000.0 as duration_us,
        k.gridX, k.gridY, k.gridZ,
        k.blockX, k.blockY, k.blockZ
    FROM CUPTI_ACTIVITY_KIND_KERNEL k
    LEFT JOIN StringIds s ON k.shortName = s.id
    WHERE s.value LIKE '%wait_flag_ge%'
    ORDER BY duration_us DESC
    """
    
    cursor.execute(query)
    rows = cursor.fetchall()
    
    if not rows:
        return {'found': False}
    
    durations = [row[2] for row in rows]
    durations_sorted = sorted(durations)
    
    n = len(durations_sorted)
    median_us = durations_sorted[n // 2] if n % 2 else (durations_sorted[n//2 - 1] + durations_sorted[n//2]) / 2
    mean_us = sum(durations) / n
    
    threshold = median_us * 3
    outliers = [row for row in rows if row[2] > threshold]
    
    return {
        'found': True,
        'total_calls': n,
        'median_us': round(median_us, 3),
        'mean_us': round(mean_us, 3),
        'max_us': round(max(durations), 3),
        'min_us': round(min(durations), 3),
        'outlier_count': len(outliers),
        'outlier_threshold_us': round(threshold, 3),
        'top_outliers': [
            {
                'duration_us': round(row[2], 3),
                'grid': f"{row[3]}x{row[4]}x{row[5]}",
                'block': f"{row[6]}x{row[7]}x{row[8]}"
            }
            for row in outliers[:10]
        ]
    }


def analyze_doorbell_operations(conn: sqlite3.Connection) -> Dict[str, Any]:
    """Extract doorbell-related kernel operations."""
    cursor = conn.cursor()
    
    doorbell_patterns = [
        '%wait_flag_ge%',
        '%doorbell_publish_res%',
        '%copy_rows_from_mapped%',
        '%resident_hits_plan%'
    ]
    
    results = {}
    for pattern in doorbell_patterns:
        query = f"""
        SELECT 
            s.value as kernel_name,
            COUNT(*) as call_count,
            SUM((k.end - k.start) / 1000000.0) as total_ms,
            AVG((k.end - k.start) / 1000000.0) as avg_ms
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        LEFT JOIN StringIds s ON k.shortName = s.id
        WHERE s.value LIKE '{pattern}'
        GROUP BY s.value
        """
        
        cursor.execute(query)
        rows = cursor.fetchall()
        
        for row in rows:
            results[row[0]] = {
                'call_count': row[1],
                'total_ms': round(row[2], 2),
                'avg_ms': round(row[3], 6)
            }
    
    return {'doorbell_operations': results}


def analyze_cuda_graphs(conn: sqlite3.Connection) -> Dict[str, Any]:
    """Analyze CUDA graph launches."""
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT name FROM sqlite_master 
        WHERE type='table' AND name LIKE '%GRAPH%'
    """)
    tables = [row[0] for row in cursor.fetchall()]
    
    if not tables:
        return {'found': False}
    
    query = """
    SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_GRAPH_LAUNCH
    """
    
    try:
        cursor.execute(query)
        count = cursor.fetchone()[0]
        return {'found': True, 'graph_launch_count': count}
    except sqlite3.OperationalError:
        return {'found': False, 'note': 'CUPTI_ACTIVITY_KIND_GRAPH_LAUNCH table not available'}


def detect_timeline_gaps(conn: sqlite3.Connection, threshold_ms: float = 1.0) -> Dict[str, Any]:
    """Detect significant gaps in kernel execution timeline."""
    cursor = conn.cursor()
    
    query = """
    SELECT 
        start,
        end,
        shortName
    FROM CUPTI_ACTIVITY_KIND_KERNEL
    ORDER BY start
    LIMIT 10000
    """
    
    cursor.execute(query)
    rows = cursor.fetchall()
    
    if len(rows) < 2:
        return {'found': False}
    
    gaps = []
    for i in range(len(rows) - 1):
        current_end = rows[i][1]
        next_start = rows[i + 1][0]
        gap_ms = (next_start - current_end) / 1000000.0
        
        if gap_ms > threshold_ms:
            gaps.append({
                'gap_ms': round(gap_ms, 3),
                'after_kernel': rows[i][2],
                'before_kernel': rows[i + 1][2]
            })
    
    gaps.sort(key=lambda x: x['gap_ms'], reverse=True)
    
    return {
        'found': True,
        'total_gaps_detected': len(gaps),
        'threshold_ms': threshold_ms,
        'top_gaps': gaps[:20]
    }


def main():
    parser = argparse.ArgumentParser(description="Analyze Nsight Systems SQLite trace")
    parser.add_argument("trace", help="Path to .sqlite trace file")
    parser.add_argument("--output-json", help="Output JSON file path")
    parser.add_argument("--gap-threshold-ms", type=float, default=1.0, 
                        help="Threshold for timeline gap detection (default: 1.0 ms)")
    
    args = parser.parse_args()
    
    trace_path = Path(args.trace)
    if not trace_path.exists():
        print(f"ERROR: Trace file not found: {trace_path}", file=sys.stderr)
        return 1
    
    try:
        conn = sqlite3.connect(str(trace_path))
        
        analysis = {
            'trace_file': str(trace_path),
            'kernel_summary': analyze_kernel_summary(conn),
            'wait_flag_ge_analysis': analyze_wait_flag_ge_kernel(conn),
            'doorbell_operations': analyze_doorbell_operations(conn),
            'cuda_graphs': analyze_cuda_graphs(conn),
            'timeline_gaps': detect_timeline_gaps(conn, args.gap_threshold_ms)
        }
        
        conn.close()
        
        output_json = json.dumps(analysis, indent=2)
        
        if args.output_json:
            output_path = Path(args.output_json)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(output_json, encoding='utf-8')
            print(f"Analysis written to: {output_path}")
        else:
            print(output_json)
        
        return 0
        
    except Exception as e:
        print(f"ERROR: Analysis failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())