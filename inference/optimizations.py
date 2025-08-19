import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
import onnx
import onnxruntime as ort
from typing import List, Dict, Tuple, Optional, Union, Any

# Add parent directory to path to import from parent modules
sys.path.append(str(Path(__file__).parent.parent))


def optimize_torch_model(
    model: torch.nn.Module,
    dynamic: bool = True,
    half_precision: bool = True,
    optimize_for_mobile: bool = False
) -> torch.nn.Module:
    """
    Optimize PyTorch model for inference.
    
    Args:
        model: PyTorch model
        dynamic: Whether to use dynamic shapes
        half_precision: Whether to use half precision (FP16)
        optimize_for_mobile: Whether to optimize for mobile deployment
        
    Returns:
        Optimized model
    """
    # Make a copy of the model
    optimized_model = model
    
    # Convert to half precision if requested and supported
    if half_precision and torch.cuda.is_available():
        optimized_model = optimized_model.half()
    
    # Set to evaluation mode
    optimized_model.eval()
    
    # Apply TorchScript optimization
    try:
        # Create a sample input tensor
        sample_input = torch.randn(1, 3, 640, 640)
        if half_precision and torch.cuda.is_available():
            sample_input = sample_input.half().cuda()
        elif torch.cuda.is_available():
            sample_input = sample_input.cuda()
        
        # Trace the model
        traced_model = torch.jit.trace(optimized_model, sample_input)
        
        # Script the model for better optimization
        scripted_model = torch.jit.script(traced_model)
        
        # Optimize for mobile if requested
        if optimize_for_mobile:
            try:
                import torch.utils.mobile_optimizer as mobile_optimizer
                scripted_model = mobile_optimizer.optimize_for_mobile(scripted_model)
            except ImportError:
                print("Mobile optimizer not available. Skipping mobile optimization.")
        
        optimized_model = scripted_model
        
    except Exception as e:
        print(f"TorchScript optimization failed: {e}")
        print("Using original model")
    
    return optimized_model


def optimize_onnx_model(
    onnx_model_path: str,
    output_path: Optional[str] = None,
    dynamic_axes: Optional[Dict] = None,
    opset_version: int = 13,
    simplify: bool = True,
    int8_quantization: bool = False
) -> str:
    """
    Optimize ONNX model for inference.
    
    Args:
        onnx_model_path: Path to ONNX model
        output_path: Path to save optimized model (if None, overwrites input)
        dynamic_axes: Dynamic axes for ONNX export
        opset_version: ONNX opset version
        simplify: Whether to simplify the model
        int8_quantization: Whether to apply INT8 quantization
        
    Returns:
        Path to optimized model
    """
    # Load the ONNX model
    model = onnx.load(onnx_model_path)
    
    # Apply ONNX optimizations
    try:
        # Check and optimize model
        onnx.checker.check_model(model)
        
        # Set default dynamic axes if not provided
        if dynamic_axes is None and 'yolo' in Path(onnx_model_path).stem.lower():
            # Default dynamic axes for YOLO models
            dynamic_axes = {
                'images': {0: 'batch', 2: 'height', 3: 'width'},  # Input
                'output0': {0: 'batch', 1: 'anchors'}  # Output
            }
        
        # Apply onnx-simplifier if available and requested
        if simplify:
            try:
                import onnxsim
                model, check = onnxsim.simplify(
                    model,
                    dynamic_input_shape=dynamic_axes is not None,
                    input_shapes={'images': [1, 3, 640, 640]} if dynamic_axes is None else None
                )
                assert check, "Simplified ONNX model could not be validated"
            except ImportError:
                print("onnx-simplifier not available. Skipping simplification.")
            except Exception as e:
                print(f"ONNX simplification failed: {e}")
                print("Using original model")
        
        # Apply quantization if requested
        if int8_quantization:
            try:
                from onnxruntime.quantization import quantize_dynamic, QuantType
                
                # Temporary path for quantized model
                temp_path = output_path or onnx_model_path.replace('.onnx', '_temp.onnx')
                
                # Save the simplified model
                onnx.save(model, temp_path)
                
                # Quantize the model
                if output_path is None:
                    output_path = onnx_model_path.replace('.onnx', '_quantized.onnx')
                
                quantize_dynamic(
                    model_input=temp_path,
                    model_output=output_path,
                    per_channel=True,
                    weight_type=QuantType.QInt8,
                    optimize_model=True
                )
                
                # Remove temporary file
                if os.path.exists(temp_path) and temp_path != onnx_model_path:
                    os.remove(temp_path)
                
                return output_path
                
            except ImportError:
                print("ONNX Runtime quantization not available. Skipping quantization.")
            except Exception as e:
                print(f"ONNX quantization failed: {e}")
                print("Using original model")
    
    except Exception as e:
        print(f"ONNX optimization failed: {e}")
        print("Using original model")
    
    # Save the optimized model
    if output_path is None:
        output_path = onnx_model_path
    
    onnx.save(model, output_path)
    
    return output_path


def create_onnx_session(
    onnx_model_path: str,
    providers: Optional[List[str]] = None,
    enable_optimization: bool = True
) -> ort.InferenceSession:
    """
    Create ONNX Runtime inference session.
    
    Args:
        onnx_model_path: Path to ONNX model
        providers: List of execution providers (e.g., ['CUDAExecutionProvider', 'CPUExecutionProvider'])
        enable_optimization: Whether to enable ONNX Runtime optimizations
        
    Returns:
        ONNX Runtime inference session
    """
    # Set default providers if not provided
    if providers is None:
        # Try to use CUDA if available
        available_providers = ort.get_available_providers()
        requested_providers = []
        
        if 'CUDAExecutionProvider' in available_providers:
            requested_providers.append('CUDAExecutionProvider')
            
        if 'CPUExecutionProvider' in available_providers:
            requested_providers.append('CPUExecutionProvider')
            
        providers = requested_providers
    
    # Set session options
    session_options = ort.SessionOptions()
    
    # Enable optimizations if requested
    if enable_optimization:
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    
    # Set execution mode
    session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    
    # Enable intra-op parallelism
    session_options.intra_op_num_threads = os.cpu_count() // 2 if os.cpu_count() else 2
    
    # Create the inference session
    try:
        session = ort.InferenceSession(
            onnx_model_path,
            sess_options=session_options,
            providers=providers
        )
        
        print(f"Created ONNX Runtime session with providers: {session.get_providers()}")
        
        return session
        
    except Exception as e:
        print(f"Error creating ONNX Runtime session: {e}")
        print("Falling back to default session")
        
        # Create a basic session without optimizations
        session = ort.InferenceSession(
            onnx_model_path,
            providers=['CPUExecutionProvider']
        )
        
        return session


def benchmark_model(
    model_path: str,
    input_size: Tuple[int, int] = (640, 640),
    iterations: int = 100,
    warmup: int = 10,
    batch_size: int = 1,
    use_onnx: bool = False,
    device: str = 'auto'
) -> Dict[str, float]:
    """
    Benchmark model inference performance.
    
    Args:
        model_path: Path to model
        input_size: Input size (height, width)
        iterations: Number of iterations for benchmark
        warmup: Number of warmup iterations
        batch_size: Batch size for inference
        use_onnx: Whether to use ONNX Runtime for inference
        device: Device to run inference on ('cuda', 'cpu', or 'auto')
        
    Returns:
        Dictionary with benchmark results
    """
    # Determine device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Create dummy input
    height, width = input_size
    dummy_input = np.random.rand(batch_size, 3, height, width).astype(np.float32)
    
    # Initialize results
    results = {
        'model_path': model_path,
        'input_size': input_size,
        'batch_size': batch_size,
        'device': device,
        'backend': 'ONNX' if use_onnx else 'PyTorch',
        'iterations': iterations,
        'warmup_iterations': warmup,
        'inference_times': [],
        'mean_inference_time': None,
        'fps': None
    }
    
    if use_onnx:
        # Benchmark ONNX model
        try:
            # Create ONNX session
            if device == 'cuda':
                providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            else:
                providers = ['CPUExecutionProvider']
                
            session = create_onnx_session(model_path, providers=providers)
            
            # Get input name
            input_name = session.get_inputs()[0].name
            
            # Warmup
            for _ in range(warmup):
                session.run(None, {input_name: dummy_input})
            
            # Benchmark
            for _ in range(iterations):
                start_time = time.time()
                session.run(None, {input_name: dummy_input})
                inference_time = time.time() - start_time
                results['inference_times'].append(inference_time)
                
        except Exception as e:
            print(f"ONNX benchmark failed: {e}")
            results['error'] = str(e)
            
    else:
        # Benchmark PyTorch model
        try:
            # Load model
            from ultralytics import YOLO
            model = YOLO(model_path)
            
            # Set device
            if device == 'cuda' and torch.cuda.is_available():
                model.to('cuda')
            else:
                model.to('cpu')
            
            # Convert dummy input to torch tensor
            dummy_tensor = torch.from_numpy(dummy_input)
            if device == 'cuda' and torch.cuda.is_available():
                dummy_tensor = dummy_tensor.cuda()
            
            # Warmup
            for _ in range(warmup):
                with torch.no_grad():
                    model(dummy_tensor, verbose=False)
            
            # Benchmark
            for _ in range(iterations):
                start_time = time.time()
                with torch.no_grad():
                    model(dummy_tensor, verbose=False)
                inference_time = time.time() - start_time
                results['inference_times'].append(inference_time)
                
        except Exception as e:
            print(f"PyTorch benchmark failed: {e}")
            results['error'] = str(e)
    
    # Calculate statistics
    if results['inference_times']:
        results['mean_inference_time'] = sum(results['inference_times']) / len(results['inference_times'])
        results['fps'] = 1.0 / results['mean_inference_time'] if results['mean_inference_time'] > 0 else 0.0
    
    return results


def enable_cuda_graph_optimization(model: torch.nn.Module) -> torch.nn.Module:
    """
    Enable CUDA Graph optimization for PyTorch model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Optimized model
    """
    # Check if CUDA is available
    if not torch.cuda.is_available():
        print("CUDA not available. Skipping CUDA Graph optimization.")
        return model
    
    try:
        # Set model to eval mode
        model.eval()
        
        # Move model to CUDA
        model = model.cuda()
        
        # Create a sample input
        sample_input = torch.randn(1, 3, 640, 640, device='cuda')
        
        # Warmup
        for _ in range(5):
            model(sample_input)
        
        # Create CUDA graphs
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            output = model(sample_input)
        
        # Create a wrapper model with CUDA Graph
        class CUDAGraphModel(torch.nn.Module):
            def __init__(self, model, graph, sample_input):
                super().__init__()
                self.model = model
                self.graph = graph
                self.sample_input = sample_input
            
            def forward(self, x):
                # Only use CUDA Graph if input has the same shape
                if x.shape == self.sample_input.shape:
                    self.sample_input.copy_(x)
                    self.graph.replay()
                    return output
                else:
                    return self.model(x)
        
        optimized_model = CUDAGraphModel(model, g, sample_input)
        
        print("CUDA Graph optimization applied.")
        
        return optimized_model
        
    except Exception as e:
        print(f"CUDA Graph optimization failed: {e}")
        print("Using original model")
        
        return model


def optimize_for_tensorrt(
    onnx_model_path: str,
    output_path: Optional[str] = None,
    fp16: bool = True,
    max_workspace_size: int = 1 << 30,  # 1GB
    input_shape: Tuple[int, int, int, int] = (1, 3, 640, 640)
) -> Optional[str]:
    """
    Optimize ONNX model for TensorRT.
    
    Args:
        onnx_model_path: Path to ONNX model
        output_path: Path to save TensorRT engine
        fp16: Whether to use FP16 precision
        max_workspace_size: Maximum workspace size in bytes
        input_shape: Input shape (batch_size, channels, height, width)
        
    Returns:
        Path to TensorRT engine
    """
    try:
        import tensorrt as trt
        
        # Set default output path if not provided
        if output_path is None:
            output_path = onnx_model_path.replace('.onnx', '.engine')
        
        # Create TensorRT logger
        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        
        # Create builder and network
        builder = trt.Builder(TRT_LOGGER)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        
        # Parse ONNX model
        parser = trt.OnnxParser(network, TRT_LOGGER)
        with open(onnx_model_path, 'rb') as f:
            if not parser.parse(f.read()):
                for error in range(parser.num_errors):
                    print(f"TensorRT ONNX parser error: {parser.get_error(error)}")
                return None
        
        # Create config
        config = builder.create_builder_config()
        config.max_workspace_size = max_workspace_size
        
        # Enable FP16 if requested and supported
        if fp16 and builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            print("Enabled FP16 mode")
        
        # Set optimal batch size
        profile = builder.create_optimization_profile()
        batch_size, channels, height, width = input_shape
        
        # Add optimization profile for dynamic batch size
        profile.set_shape("images", (1, channels, height, width), (batch_size, channels, height, width), (batch_size * 2, channels, height, width))
        config.add_optimization_profile(profile)
        
        # Build engine
        print("Building TensorRT engine. This may take a while...")
        engine = builder.build_engine(network, config)
        if engine is None:
            print("Failed to build TensorRT engine")
            return None
        
        # Save engine
        with open(output_path, 'wb') as f:
            f.write(engine.serialize())
        
        print(f"TensorRT engine saved to {output_path}")
        
        return output_path
        
    except ImportError:
        print("TensorRT not available. Skipping TensorRT optimization.")
        return None
    except Exception as e:
        print(f"TensorRT optimization failed: {e}")
        return None


def apply_all_optimizations(
    model_path: str,
    output_dir: str = './optimized_models',
    input_size: Tuple[int, int] = (640, 640),
    batch_size: int = 1,
    run_benchmark: bool = True,
    enable_cuda_graph: bool = True,
    enable_tensorrt: bool = True,
    enable_quantization: bool = True
) -> Dict[str, str]:
    """
    Apply all available optimizations to the model.
    
    Args:
        model_path: Path to model
        output_dir: Directory to save optimized models
        input_size: Input size (height, width)
        batch_size: Batch size for inference
        run_benchmark: Whether to run benchmark on optimized models
        enable_cuda_graph: Whether to enable CUDA Graph optimization
        enable_tensorrt: Whether to enable TensorRT optimization
        enable_quantization: Whether to enable quantization
        
    Returns:
        Dictionary with paths to optimized models
    """
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Initialize results
    results = {
        'original': model_path,
        'onnx': None,
        'onnx_optimized': None,
        'onnx_quantized': None,
        'tensorrt': None,
        'benchmark': {}
    }
    
    # Check if input is already ONNX
    is_onnx = model_path.endswith('.onnx')
    
    # Export to ONNX if needed
    if not is_onnx:
        try:
            from ultralytics import YOLO
            model = YOLO(model_path)
            
            # Export to ONNX
            print("Exporting to ONNX...")
            onnx_path = model.export(
                format='onnx',
                dynamic=True,
                simplify=True,
                opset=13,
                imgsz=input_size
            )
            
            results['onnx'] = str(onnx_path)
            
            # Benchmark original model
            if run_benchmark:
                print("Benchmarking original model...")
                benchmark_results = benchmark_model(
                    model_path,
                    input_size=input_size,
                    batch_size=batch_size,
                    use_onnx=False
                )
                results['benchmark']['original'] = benchmark_results
            
        except Exception as e:
            print(f"ONNX export failed: {e}")
            results['onnx'] = None
    else:
        results['onnx'] = model_path
    
    # Optimize ONNX model
    if results['onnx']:
        try:
            # Optimize ONNX model
            print("Optimizing ONNX model...")
            onnx_optimized_path = str(output_path / f"{Path(results['onnx']).stem}_optimized.onnx")
            onnx_optimized_path = optimize_onnx_model(
                results['onnx'],
                onnx_optimized_path,
                simplify=True,
                int8_quantization=False
            )
            
            results['onnx_optimized'] = onnx_optimized_path
            
            # Benchmark optimized ONNX model
            if run_benchmark:
                print("Benchmarking optimized ONNX model...")
                benchmark_results = benchmark_model(
                    onnx_optimized_path,
                    input_size=input_size,
                    batch_size=batch_size,
                    use_onnx=True
                )
                results['benchmark']['onnx_optimized'] = benchmark_results
            
            # Apply quantization if requested
            if enable_quantization:
                try:
                    print("Applying INT8 quantization...")
                    onnx_quantized_path = str(output_path / f"{Path(results['onnx']).stem}_quantized.onnx")
                    onnx_quantized_path = optimize_onnx_model(
                        results['onnx'],
                        onnx_quantized_path,
                        simplify=True,
                        int8_quantization=True
                    )
                    
                    results['onnx_quantized'] = onnx_quantized_path
                    
                    # Benchmark quantized ONNX model
                    if run_benchmark:
                        print("Benchmarking quantized ONNX model...")
                        benchmark_results = benchmark_model(
                            onnx_quantized_path,
                            input_size=input_size,
                            batch_size=batch_size,
                            use_onnx=True
                        )
                        results['benchmark']['onnx_quantized'] = benchmark_results
                        
                except Exception as e:
                    print(f"ONNX quantization failed: {e}")
            
            # Apply TensorRT optimization if requested
            if enable_tensorrt and torch.cuda.is_available():
                try:
                    print("Applying TensorRT optimization...")
                    tensorrt_path = str(output_path / f"{Path(results['onnx']).stem}_tensorrt.engine")
                    tensorrt_path = optimize_for_tensorrt(
                        onnx_optimized_path,
                        tensorrt_path,
                        fp16=True,
                        input_shape=(batch_size, 3, input_size[0], input_size[1])
                    )
                    
                    results['tensorrt'] = tensorrt_path
                    
                except Exception as e:
                    print(f"TensorRT optimization failed: {e}")
            
        except Exception as e:
            print(f"ONNX optimization failed: {e}")
    
    # Apply CUDA Graph optimization if requested
    if enable_cuda_graph and torch.cuda.is_available() and not is_onnx:
        try:
            print("Applying CUDA Graph optimization...")
            from ultralytics import YOLO
            model = YOLO(model_path)
            
            # Apply CUDA Graph optimization
            optimized_model = enable_cuda_graph_optimization(model.model)
            model.model = optimized_model
            
            # Benchmark CUDA Graph optimized model
            if run_benchmark:
                print("Benchmarking CUDA Graph optimized model...")
                benchmark_results = benchmark_model(
                    model_path,
                    input_size=input_size,
                    batch_size=batch_size,
                    use_onnx=False,
                    device='cuda'
                )
                results['benchmark']['cuda_graph'] = benchmark_results
                
        except Exception as e:
            print(f"CUDA Graph optimization failed: {e}")
    
    return results


def main():
    """Main function for performance optimizations."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Apply performance optimizations to YOLOv11n models')
    
    parser.add_argument('model_path', type=str, help='Path to model file')
    parser.add_argument('--output_dir', type=str, default='./optimized_models',
                      help='Directory to save optimized models')
    parser.add_argument('--input_size', type=int, nargs=2, default=[640, 640],
                      help='Input size (height, width)')
    parser.add_argument('--batch_size', type=int, default=1,
                      help='Batch size for inference')
    parser.add_argument('--benchmark', action='store_true',
                      help='Run benchmark on optimized models')
    parser.add_argument('--no_cuda_graph', action='store_true',
                      help='Disable CUDA Graph optimization')
    parser.add_argument('--no_tensorrt', action='store_true',
                      help='Disable TensorRT optimization')
    parser.add_argument('--no_quantization', action='store_true',
                      help='Disable quantization')
    
    args = parser.parse_args()
    
    # Apply all optimizations
    results = apply_all_optimizations(
        model_path=args.model_path,
        output_dir=args.output_dir,
        input_size=tuple(args.input_size),
        batch_size=args.batch_size,
        run_benchmark=args.benchmark,
        enable_cuda_graph=not args.no_cuda_graph,
        enable_tensorrt=not args.no_tensorrt,
        enable_quantization=not args.no_quantization
    )
    
    # Print results
    print("\nOptimization Results:")
    print(f"Original model: {results['original']}")
    print(f"ONNX model: {results['onnx']}")
    print(f"Optimized ONNX model: {results['onnx_optimized']}")
    print(f"Quantized ONNX model: {results['onnx_quantized']}")
    print(f"TensorRT engine: {results['tensorrt']}")
    
    if args.benchmark and results['benchmark']:
        print("\nBenchmark Results:")
        for model_type, benchmark in results['benchmark'].items():
            if 'mean_inference_time' in benchmark:
                print(f"{model_type}: {benchmark['mean_inference_time']*1000:.2f} ms/inference "
                      f"({benchmark['fps']:.2f} FPS)")


if __name__ == '__main__':
    main()