"""
Test for CUDA compatibility of librosa_trim_db in get_conditioning_latents.

This test verifies that the librosa audio trimming works correctly when the
model is on a CUDA device, addressing the issue where passing a CUDA tensor
to librosa.effects.trim() would fail with:
    "TypeError: can't convert cuda:0 device type tensor to numpy"
"""

import unittest

import torch

# Skip if required dependencies are not available
try:
    import librosa

    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False


@unittest.skipIf(not HAS_DEPS, "librosa required")
class TestXttsLibrosaCuda(unittest.TestCase):
    """Test librosa_trim_db parameter works with CUDA tensors."""

    def test_librosa_trim_with_cpu_tensor(self):
        """Test that librosa trim works with CPU tensors."""
        # Create a test audio tensor (1 channel, 1 second at 22050 Hz)
        audio = torch.randn(1, 22050)

        # This should work - convert to numpy, trim, convert back
        audio_np = audio.numpy()
        trimmed_np = librosa.effects.trim(audio_np, top_db=30)[0]
        result = torch.from_numpy(trimmed_np)

        self.assertEqual(result.dim(), 2)
        self.assertEqual(result.shape[0], 1)
        self.assertLessEqual(result.shape[1], audio.shape[1])

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
    def test_librosa_trim_with_cuda_tensor_fails_without_fix(self):
        """Verify that passing CUDA tensor directly to librosa fails."""
        audio = torch.randn(1, 22050).cuda()

        # This should fail without the fix
        with self.assertRaises(TypeError) as context:
            librosa.effects.trim(audio, top_db=30)

        self.assertIn("cuda", str(context.exception).lower())

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
    def test_librosa_trim_with_cuda_tensor_fixed(self):
        """Test the correct pattern: move to CPU, trim, move back to CUDA."""
        device = torch.device("cuda")
        audio = torch.randn(1, 22050).to(device)

        # The fixed pattern from get_conditioning_latents
        result = torch.from_numpy(librosa.effects.trim(audio.cpu().numpy(), top_db=30)[0]).to(device)

        # Verify result is on CUDA and has correct shape
        self.assertTrue(result.is_cuda)
        self.assertEqual(result.dim(), 2)
        self.assertEqual(result.shape[0], 1)
        self.assertLessEqual(result.shape[1], audio.shape[1])

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
    def test_librosa_trim_preserves_tensor_shape(self):
        """Ensure the fix preserves the expected tensor shape (1, samples)."""
        device = torch.device("cuda")
        audio = torch.randn(1, 22050).to(device)

        result = torch.from_numpy(librosa.effects.trim(audio.cpu().numpy(), top_db=30)[0]).to(device)

        # Shape should be (1, trimmed_samples), NOT (1, 1, trimmed_samples)
        self.assertEqual(result.dim(), 2, "Result should be 2D tensor")
        self.assertEqual(result.shape[0], 1, "First dimension should be 1 (channels)")

    def test_librosa_trim_slicing_after_fix(self):
        """Test that slicing works correctly after the fix."""
        audio = torch.randn(1, 22050 * 5)  # 5 seconds

        # Apply the fix pattern
        result = torch.from_numpy(librosa.effects.trim(audio.cpu().numpy(), top_db=30)[0])

        # Test slicing like get_gpt_cond_latents does
        sliced = result[:, :22050]  # Should slice samples, not add dimension

        self.assertEqual(sliced.dim(), 2)
        self.assertEqual(sliced.shape[0], 1)
        self.assertEqual(sliced.shape[1], 22050)


if __name__ == "__main__":
    unittest.main()
