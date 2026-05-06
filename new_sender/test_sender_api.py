"""
test_sender_api.py - Test script for sender_v2.py API endpoints

Usage:
1. First start the server: python sender_v2.py
2. Then run this test: python test_sender_api.py
"""

import requests
import struct
import numpy as np
import time

BASE_URL = "http://127.0.0.1:8000"


def test_infer_mv():
    """Test /infer_mv endpoint"""
    print("\n" + "="*60)
    print("Testing /infer_mv")
    print("="*60)

    frame_id = 10
    width4 = 44  # 176 / 4
    height4 = 36  # 144 / 4

    # Create fake MV data (2 channels, h4*w4 each = int16)
    mv_size = width4 * height4 * 2 * 2  # 2 bytes per int16
    fake_mv = np.random.randint(-50, 50, size=(height4, width4, 2), dtype=np.int16)
    mv_bytes = fake_mv.tobytes()

    print(f"Sending: frame_id={frame_id}, width4={width4}, height4={height4}")
    print(f"MV size: {len(mv_bytes)} bytes")
    print(f"MV shape: {fake_mv.shape}")

    headers = {
        "X-Width4": str(width4),
        "X-Height4": str(height4),
        "X-T": str(frame_id),
    }

    response = requests.post(f"{BASE_URL}/infer_mv", data=mv_bytes, headers=headers)
    print(f"Response: {response.json()}")
    print(f"Status code: {response.status_code}")


def test_infer_curr_mv():
    """Test /infer_curr_mv endpoint"""
    print("\n" + "="*60)
    print("Testing /infer_curr_mv")
    print("="*60)

    frame_id = 10
    width4 = 44
    height4 = 36

    # Create fake MV data
    fake_mv = np.random.randint(-50, 50, size=(height4, width4, 2), dtype=np.int16)
    mv_bytes = fake_mv.tobytes()

    print(f"Sending: frame_id={frame_id}, width4={width4}, height4={height4}")
    print(f"MV size: {len(mv_bytes)} bytes")

    headers = {
        "X-Width4": str(width4),
        "X-Height4": str(height4),
        "X-T": str(frame_id),
    }

    response = requests.post(f"{BASE_URL}/infer_curr_mv", data=mv_bytes, headers=headers)
    print(f"Response: {response.json()}")
    print(f"Status code: {response.status_code}")


def test_infer_yuv():
    """Test /infer_yuv endpoint"""
    print("\n" + "="*60)
    print("Testing /infer_yuv")
    print("="*60)

    t = 10
    w = 176  # width4 * 4
    h = 144  # height4 * 4

    # Create fake YUV420 data
    y_size = w * h
    uv_size = (w // 2) * (h // 2)
    yuv_size = y_size + 2 * uv_size

    fake_yuv = np.random.randint(0, 255, size=yuv_size, dtype=np.uint8).tobytes()

    print(f"Sending: t={t}, w={w}, h={h}")
    print(f"YUV size: {len(fake_yuv)} bytes (expected: {yuv_size})")

    headers = {
        "X-W": str(w),
        "X-H": str(h),
        "X-T": str(t),
    }

    response = requests.post(f"{BASE_URL}/infer_yuv", data=fake_yuv, headers=headers)
    print(f"Response: {response.json()}")
    print(f"Status code: {response.status_code}")


def test_acked_frame_full():
    """Test /acked_frame endpoint with full ACK"""
    print("\n" + "="*60)
    print("Testing /acked_frame (FULL ACK)")
    print("="*60)

    frame_id = 10
    is_idr = 0
    is_complete = 1
    n_slices = 0

    # Pack body: frame_id, is_idr, n, [slice_ids]
    body = struct.pack("<III", frame_id, is_idr, n_slices)

    print(f"Sending (body): frame_id={frame_id}, is_idr={is_idr}, n_slices={n_slices}")
    print(f"Body hex: {body.hex()}")

    headers = {
        "frame_id": str(frame_id),
        "is_idr": str(is_idr),
        "is_complete": str(is_complete),
    }

    response = requests.post(f"{BASE_URL}/acked_frame", data=body, headers=headers)
    print(f"Response: {response.json()}")
    print(f"Status code: {response.status_code}")


def test_acked_frame_partial():
    """Test /acked_frame endpoint with partial ACK"""
    print("\n" + "="*60)
    print("Testing /acked_frame (PARTIAL ACK)")
    print("="*60)

    frame_id = 11
    is_idr = 0
    is_complete = 0
    slice_ids = [1, 3, 5]

    # Pack body: frame_id, is_idr, n, [slice_ids]
    n_slices = len(slice_ids)
    body = struct.pack("<III", frame_id, is_idr, n_slices)
    body += struct.pack("<" + "H" * n_slices, *slice_ids)

    print(f"Sending (body): frame_id={frame_id}, is_idr={is_idr}, n_slices={n_slices}")
    print(f"slice_ids: {slice_ids}")
    print(f"Body hex: {body.hex()}")

    headers = {
        "frame_id": str(frame_id),
        "is_idr": str(is_idr),
        "is_complete": str(is_complete),
    }

    response = requests.post(f"{BASE_URL}/acked_frame", data=body, headers=headers)
    print(f"Response: {response.json()}")
    print(f"Status code: {response.status_code}")


def test_slice_first_mb():
    """Test /slice_first_mb endpoint"""
    print("\n" + "="*60)
    print("Testing /slice_first_mb")
    print("="*60)

    width = 11  # MB width
    height = 9  # MB height
    slice_num = 4

    # First MB addresses for each slice
    first_mbs = [0, 33, 66, 99]  # Example addresses

    # Pack as uint16 network byte order
    body = struct.pack("!" + "H" * len(first_mbs), *first_mbs)

    print(f"Sending: width={width}, height={height}, slice_num={slice_num}")
    print(f"first_mbs: {first_mbs}")
    print(f"Body hex: {body.hex()}")

    headers = {
        "X-Width": str(width),
        "X-Height": str(height),
        "X-slice_num": str(slice_num),
    }

    response = requests.post(f"{BASE_URL}/slice_first_mb", data=body, headers=headers)
    print(f"Response: {response.json()}")
    print(f"Status code: {response.status_code}")


def test_get_mask():
    """Test /get_mask endpoint"""
    print("\n" + "="*60)
    print("Testing /get_mask")
    print("="*60)

    frame_id = 12
    type_val = 1
    threshold = 5.0

    print(f"Sending: frame_id={frame_id}, type={type_val}, threshold={threshold}")

    headers = {
        "X-T": str(frame_id),
        "X-Type": str(type_val),
        "X-Threshold": str(threshold),
    }

    response = requests.get(f"{BASE_URL}/get_mask", headers=headers)
    print(f"Status code: {response.status_code}")

    if response.headers.get("X-Height"):
        h = int(response.headers["X-Height"])
        w = int(response.headers["X-Width"])
        print(f"Response headers: X-Height={h}, X-Width={w}")
        print(f"Body size: {len(response.content)} bytes")
        # Decode mask
        mask = np.frombuffer(response.content, dtype=np.uint8).reshape((h, w))
        print(f"Mask shape: {mask.shape}")
        print(f"Non-zero blocks: {np.count_nonzero(mask)}")
    else:
        print(f"Response (JSON): {response.json()}")


def test_stats():
    """Test /stats endpoint"""
    print("\n" + "="*60)
    print("Testing /stats")
    print("="*60)

    response = requests.get(f"{BASE_URL}/stats")
    print(f"Status code: {response.status_code}")
    print(f"Response:")
    import json
    print(json.dumps(response.json(), indent=2))


def run_full_test_sequence():
    """Run a complete test sequence simulating encoder flow"""
    print("\n" + "#"*70)
    print("# Full Test Sequence (Simulating Encoder Flow)")
    print("#"*70)

    # Step 1: Set slice configuration
    test_slice_first_mb()
    time.sleep(0.1)

    # Step 2: Send MV and YUV for frame 10
    test_infer_mv()  # This stores prev_mv for frame 11
    test_infer_curr_mv()  # This stores curr_mv for frame 10
    test_infer_yuv()  # This should trigger timer for frame 10
    time.sleep(0.2)

    # Step 3: Get stats
    test_stats()

    # Step 4: Send ACK
    test_acked_frame_full()
    time.sleep(0.1)

    # Step 5: Get stats again
    test_stats()

    # Step 6: Try get_mask (should return None since no error)
    test_get_mask()


if __name__ == "__main__":
    print("="*70)
    print("Sender V2 API Test Script")
    print("="*70)
    print(f"Target server: {BASE_URL}")
    print("Make sure the server is running: python sender_v2.py")
    print("="*70)

    try:
        # Check if server is running
        response = requests.get(f"{BASE_URL}/stats", timeout=2)
        print(f"Server is running! (status: {response.status_code})")
    except requests.exceptions.ConnectionError:
        print("ERROR: Server is not running!")
        print("Please start the server first: python sender_v2.py")
        exit(1)

    # Run individual tests
    test_slice_first_mb()
    test_infer_mv()
    test_infer_curr_mv()
    test_infer_yuv()
    test_acked_frame_full()
    test_acked_frame_partial()
    test_get_mask()
    test_stats()

    print("\n" + "#"*70)
    print("# All tests completed!")
    print("#"*70)