"""
test_error_tracker.py - Test script for ErrorTracker functionality

Test cases:
1. Frame x loss - generate random residual error (Y plane), visualize
2. Error propagation to x+4 using simple shift MV, visualize
3. Cascading loss at x+2 - accumulate errors from multiple losses
4. Partial refresh at x+4 - optimistic assumption and rollback on loss
"""

import os
import sys
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from new_sender.error_tracker import ErrorTracker, ErrorFrame


# ==================== Test Configuration ====================

H, W = 64, 64  # Frame dimensions
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "test_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device('cpu')


def save_error_image(error_y: torch.Tensor, title: str, filename: str,
                     cmap: str = 'RdBu_r', vmin: float = -50, vmax: float = 50):
    """Save error visualization as image"""
    error_np = error_y.numpy()

    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(error_np, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=100)
    plt.close()
    print(f"Saved: {filename}")


def generate_random_error(height: int, width: int, num_blocks: int = 10,
                          block_size: int = 8, max_error: float = 40.0) -> torch.Tensor:
    """Generate random block-based error pattern"""
    error = torch.zeros(height, width, dtype=torch.float32)

    for _ in range(num_blocks):
        # Random block position
        y = np.random.randint(0, height - block_size)
        x = np.random.randint(0, width - block_size)

        # Random error value
        err_val = np.random.uniform(-max_error, max_error)

        error[y:y+block_size, x:x+block_size] = err_val

    return error


def generate_shift_mv(height: int, width: int, shift_x: float, shift_y: float) -> torch.Tensor:
    """Generate constant shift motion vector"""
    mv = torch.zeros(2, height, width, dtype=torch.float32)
    mv[0] = shift_x  # dx
    mv[1] = shift_y  # dy
    return mv


def generate_region_mask(height: int, width: int,
                         num_regions: int = 3, region_size: int = 16) -> np.ndarray:
    """Generate random refresh region mask"""
    mask = np.zeros((height, width), dtype=bool)

    for _ in range(num_regions):
        y = np.random.randint(0, height - region_size)
        x = np.random.randint(0, width - region_size)
        mask[y:y+region_size, x:x+region_size] = True

    return mask


# ==================== Test Case 1: Initial Error ====================

def test_case_1_initial_error():
    """
    Test Case 1: Frame x loss - generate random residual error (Y plane)

    Scenario:
    - Frame x is lost during transmission
    - We use MV prediction to recover frame x
    - The difference between recovered and original frame_x is the error
    - Store this error in ErrorTracker
    """
    print("\n" + "="*60)
    print("Test Case 1: Initial Error on Frame x Loss")
    print("="*60)

    tracker = ErrorTracker(device=device)

    frame_x = 10  # Frame index where loss occurs

    # Generate random error (simulating reconstruction error)
    error_y = generate_random_error(H, W, num_blocks=15, block_size=8, max_error=40.0)
    error_u = torch.zeros(H, W, dtype=torch.float32)  # Simplified: no U/V error for this test
    error_v = torch.zeros(H, W, dtype=torch.float32)

    # Initialize error in tracker
    tracker.initialize_error(error_y, error_u, error_v, frame_x)

    # Get current error
    current_error = tracker.get_current_error()

    print(f"  Frame {frame_x} lost")
    print(f"  Total error magnitude: {current_error.total_error():.2f}")
    print(f"  Nonzero pixels: {current_error.nonzero_count()}")

    # Save visualization
    save_error_image(current_error.error_y,
                     f"Test 1: Initial Error at Frame {frame_x}",
                     "test_1_initial_error.png")

    return tracker


# ==================== Test Case 2: Error Propagation ====================

def test_case_2_error_propagation(tracker: ErrorTracker):
    """
    Test Case 2: Propagate error from frame x to frame x+4 using shift MV

    Scenario:
    - Error at frame x needs to be propagated to current encoding frame x+4
    - Use simple shift MV (e.g., shift right by 3 pixels, down by 2 pixels)
    - The propagated error represents accumulated error at frame x+4
    """
    print("\n" + "="*60)
    print("Test Case 2: Error Propagation to Frame x+4")
    print("="*60)

    initial_frame = tracker.get_current_frame_index()

    # Propagate error through multiple frames
    shifts = [(3.0, 2.0), (2.0, 1.0), (1.0, 0.5), (0.0, 0.0)]  # dx, dy for each frame

    current_frame = initial_frame

    for i, (dx, dy) in enumerate(shifts):
        target_frame = initial_frame + i + 1

        # Generate shift MV
        mv = generate_shift_mv(H, W, dx, dy)

        # Propagate error
        tracker.propagate_error(mv, target_frame, H, W)

        current_frame = target_frame

        print(f"  Propagated to frame {target_frame} with shift ({dx}, {dy})")

    # Get propagated error at frame x+4
    propagated_error = tracker.get_current_error()

    print(f"  Current frame: {tracker.get_current_frame_index()}")
    print(f"  Total error magnitude: {propagated_error.total_error():.2f}")
    print(f"  Nonzero pixels: {propagated_error.nonzero_count()}")

    # Save visualization
    save_error_image(propagated_error.error_y,
                     f"Test 2: Propagated Error at Frame {initial_frame + 4}",
                     "test_2_propagated_error.png")

    return tracker


# ==================== Test Case 3: Cascading Loss ====================

def test_case_3_cascading_loss(tracker: ErrorTracker):
    """
    Test Case 3: Cascading loss at frame x+2

    Scenario:
    - Frame x was lost, error was initialized
    - Error propagated to frame x+2
    - Now frame x+2 is also lost
    - We need to:
      1. Get previous error (from x) propagated to x+2
      2. Add new error from x+2 loss (recovery error)
      3. The accumulated error is the sum of propagated old error + new error

    Details:
    - When frame x loss, we get recovered Y_x (using MV prediction)
    - Error_x = Original_Y_x - Recovered_Y_x
    - When frame x+2 loss:
      - First propagate Error_x to x+2 using MV of x+1
      - At x+2, we use recovered Y_x+2
      - The reference for x+2 recovery is actually prev_yuv + propagated_error
      - So new Error_x+2 = Original_Y_x+2 - Recovered_Y_x+2
      - Total Error at x+2 = Propagated_Error_x + New_Error_x+2
    """
    print("\n" + "="*60)
    print("Test Case 3: Cascading Loss at Frame x+2")
    print("="*60)

    current_frame = tracker.get_current_frame_index()
    loss_frame = current_frame - 2  # Simulate loss at frame x+2

    # First, propagate existing error to loss frame
    print(f"  Step 1: Propagate existing error to frame {loss_frame}")

    # Create MV for propagation (reverse the propagation we did earlier)
    # In practice, this would use actual MV from encoder
    mv_reverse = generate_shift_mv(H, W, -1.0, -0.5)  # Reverse shift

    # For this test, we simulate by manually setting error at loss_frame
    # In real scenario, we would have tracked error at each frame

    # Generate new error at frame x+2 (second loss)
    new_error_y = generate_random_error(H, W, num_blocks=8, block_size=8, max_error=30.0)
    new_error_u = torch.zeros(H, W, dtype=torch.float32)
    new_error_v = torch.zeros(H, W, dtype=torch.float32)

    print(f"  Step 2: Frame {loss_frame} also lost, adding new error")

    # Add the new error to existing accumulated error
    tracker.add_error(new_error_y, new_error_u, new_error_v, loss_frame)

    # Get accumulated error
    accumulated_error = tracker.get_current_error()

    print(f"  Current frame after adding: {tracker.get_current_frame_index()}")
    print(f"  Total error magnitude: {accumulated_error.total_error():.2f}")
    print(f"  Nonzero pixels: {accumulated_error.nonzero_count()}")

    # Save visualization
    save_error_image(accumulated_error.error_y,
                     f"Test 3: Accumulated Error after Frame {loss_frame} Loss",
                     "test_3_accumulated_error.png")

    return tracker


# ==================== Test Case 4: Partial Refresh and Rollback ====================

def test_case_4_refresh_and_rollback(tracker: ErrorTracker):
    """
    Test Case 4: Partial refresh at frame x+4 with rollback

    Scenario:
    - We have accumulated error at frame x+4
    - We decide to refresh some regions (greedy approach)
    - prepare_refresh() saves the error and clears it
    - Optimistic: assume refresh will succeed, proceed to frame x+5

    Case 4a: Refresh succeeds (ACK received)
    - confirm_refresh() removes pending state
    - Error in refreshed region is permanently cleared

    Case 4b: Refresh fails (timeout/loss)
    - rollback_refresh() restores the saved error
    - Error is back to state before refresh
    - Now we're back to scenario similar to Test Case 1
    """
    print("\n" + "="*60)
    print("Test Case 4: Partial Refresh and Rollback")
    print("="*60)

    # Get current state before refresh
    error_before = tracker.get_current_error()
    error_before_y = error_before.error_y.clone()

    print(f"  Error before refresh: {error_before.total_error():.2f}")

    # Generate refresh region mask
    refresh_mask = generate_region_mask(H, W, num_regions=4, region_size=16)

    refresh_frame = tracker.get_current_frame_index() + 2  # Frame x+4

    print(f"  Step 1: Prepare refresh at frame {refresh_frame}")
    print(f"  Refreshing {refresh_mask.sum()} pixels")

    # Prepare refresh (greedy - error is cleared immediately)
    refresh_id = tracker.prepare_refresh(refresh_frame, refresh_mask)

    # Check error after refresh
    error_after_prepare = tracker.get_current_error()
    print(f"  Error after prepare_refresh: {error_after_prepare.total_error():.2f}")
    print(f"  Pending refreshes: {len(tracker._pending_refreshes)}")

    # Save visualization after prepare
    save_error_image(error_after_prepare.error_y,
                     f"Test 4a: Error After prepare_refresh (Greedy Clear)",
                     "test_4a_after_prepare.png")

    # Save mask visualization
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(refresh_mask, cmap='gray')
    ax.set_title("Refresh Region Mask")
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "test_4_refresh_mask.png"), dpi=100)
    plt.close()

    # ---------- Case 4a: Refresh Succeeds ----------
    print("\n  Case 4a: Refresh Succeeds (ACK received)")

    # For this test, we'll simulate success by confirming
    tracker.confirm_refresh(refresh_id)

    error_after_confirm = tracker.get_current_error()
    print(f"  Error after confirm_refresh: {error_after_confirm.total_error():.2f}")
    print(f"  Pending refreshes: {len(tracker._pending_refreshes)}")

    # ---------- Case 4b: Refresh Fails (Rollback) ----------
    print("\n  Case 4b: Refresh Fails (Simulating timeout/loss)")

    # Reset tracker and test rollback scenario
    tracker.clear_error()

    # Re-initialize with same error
    tracker.initialize_error(error_before_y,
                            torch.zeros(H, W),
                            torch.zeros(H, W), 10)

    # Propagate to refresh frame
    tracker.propagate_error(generate_shift_mv(H, W, 0, 0), refresh_frame, H, W)

    # Prepare refresh again
    refresh_id_2 = tracker.prepare_refresh(refresh_frame, refresh_mask)

    error_greedy = tracker.get_current_error()
    print(f"  Error after greedy clear: {error_greedy.total_error():.2f}")

    # Now simulate timeout - rollback
    print(f"  Step 2: Refresh frame {refresh_frame} timeout, rollback")

    tracker.rollback_refresh(refresh_id_2)

    error_after_rollback = tracker.get_current_error()
    print(f"  Error after rollback: {error_after_rollback.total_error():.2f}")
    print(f"  Pending refreshes: {len(tracker._pending_refreshes)}")

    # Check that error is restored (approximately - may have small numerical differences)
    # The key is that the restored error should be similar to original
    error_diff = (error_after_rollback.error_y - error_before_y).abs().sum().item()
    total_before = error_before_y.abs().sum().item()
    restoration_ratio = 1.0 - (error_diff / total_before)

    print(f"  Error restoration ratio: {restoration_ratio:.4f} (1.0 = perfect)")
    print(f"  Error difference from original: {error_diff:.2f}")

    # Save visualizations
    save_error_image(error_after_rollback.error_y,
                     "Test 4b: Error After rollback_refresh (Error Restored)",
                     "test_4b_after_rollback.png")

    # Compare all states
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))

    axes[0, 0].imshow(error_before_y.numpy(), cmap='RdBu_r', vmin=-50, vmax=50)
    axes[0, 0].set_title("Before Refresh")
    axes[0, 0].axis('off')

    axes[0, 1].imshow(refresh_mask, cmap='gray')
    axes[0, 1].set_title("Refresh Mask")
    axes[0, 1].axis('off')

    axes[1, 0].imshow(error_greedy.error_y.numpy(), cmap='RdBu_r', vmin=-50, vmax=50)
    axes[1, 0].set_title("After prepare_refresh (Greedy)")
    axes[1, 0].axis('off')

    axes[1, 1].imshow(error_after_rollback.error_y.numpy(), cmap='RdBu_r', vmin=-50, vmax=50)
    axes[1, 1].set_title("After rollback_refresh")
    axes[1, 1].axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "test_4_comparison.png"), dpi=150)
    plt.close()

    print("\n  Saved comparison image: test_4_comparison.png")

    return tracker


# ==================== Main Test Runner ====================

def run_all_tests():
    """Run all test cases in sequence"""
    print("\n" + "#"*70)
    print("# ErrorTracker Test Suite")
    print("#"*70)

    print(f"\nOutput directory: {OUTPUT_DIR}")
    print(f"Frame dimensions: {H}x{W}")

    # Test Case 1
    tracker = test_case_1_initial_error()

    # Test Case 2
    tracker = test_case_2_error_propagation(tracker)

    # Test Case 3
    tracker = test_case_3_cascading_loss(tracker)

    # Test Case 4
    tracker = test_case_4_refresh_and_rollback(tracker)

    print("\n" + "#"*70)
    print("# All Tests Completed")
    print("#"*70)

    print(f"\nGenerated files in {OUTPUT_DIR}:")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        print(f"  - {f}")

    # Print final tracker stats
    print("\nFinal ErrorTracker Stats:")
    print(tracker.debug_print())

    tracker.close()


if __name__ == "__main__":
    run_all_tests()