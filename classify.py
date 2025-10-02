#!/usr/bin/env python3

import os
import cv2
import numpy as np
import argparse

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    from tensorflow.lite.python.interpreter import Interpreter


def decode_predictions(characters, y):
    batch_texts = []
    for batch_item in y:  # for each image in the batch
        text = ''.join(characters[np.argmax(char_vec)] for char_vec in batch_item)
        batch_texts.append(text)
    return batch_texts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-name', type=str, required=True, help='TFLite model file (.tflite)')
    parser.add_argument('--captcha-dir', type=str, required=True, help='Directory with captchas to break')
    parser.add_argument('--output', type=str, required=True, help='Output file for results')
    parser.add_argument('--symbols', type=str, required=True, help='File with captcha symbols')
    parser.add_argument('--verbose', action='store_true', help='Print detailed predictions')
    args = parser.parse_args()

    # Load symbols
    with open(args.symbols, 'r') as f:
        captcha_symbols = f.readline().strip()

    print(f"Loading TFLite model from {args.model_name}...")
    interpreter = Interpreter(model_path=args.model_name)
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Sort outputs by name to ensure correct character order
    output_details_sorted = sorted(output_details, key=lambda x: x['name'])
    
    if args.verbose:
        print(f"Input shape: {input_details[0]['shape']}")
        print(f"Number of output tensors: {len(output_details_sorted)}")
        for i, output in enumerate(output_details_sorted):
            print(f"  Output {i} ({output['name']}): {output['shape']}")
        print(f"Number of symbols: {len(captcha_symbols)}")

    print(f"\nPredicting captchas from {args.captcha_dir}...")
    
    results = []  # Store results for sorting later
    
    for img_file in sorted(os.listdir(args.captcha_dir)):
        img_path = os.path.join(args.captcha_dir, img_file)
        
        # Skip non-image files
        if not img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
        
        # Load and preprocess image
        raw_data = cv2.imread(img_path)
        
        if raw_data is None:
            print(f"Warning: Could not read {img_file}, skipping...")
            continue
        
        # Convert BGR to RGB
        rgb_data = cv2.cvtColor(raw_data, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1]
        image = np.array(rgb_data, dtype=np.float32) / 255.0
        
        # Add batch dimension
        image = np.expand_dims(image, axis=0)

        # Set input tensor
        interpreter.set_tensor(input_details[0]['index'], image)
        interpreter.invoke()

        # Handle both single and multiple output tensors
        if len(output_details_sorted) > 1:
            # Multiple outputs (one per character position)
            predictions = []
            for i, output in enumerate(output_details_sorted):
                output_data = interpreter.get_tensor(output['index'])
                predictions.append(output_data)
                
                if args.verbose:
                    # Show top prediction for each character
                    char_probs = output_data[0]
                    top_idx = np.argmax(char_probs)
                    top_prob = char_probs[top_idx]
                    print(f"    {output['name']}: {captcha_symbols[top_idx]} (prob: {top_prob:.3f})")
            
            # Stack predictions and reshape
            predictions = np.array(predictions)
            predictions = predictions.transpose(1, 0, 2)
        else:
            # Single flattened output
            output_data = interpreter.get_tensor(output_details_sorted[0]['index'])
            output_size = output_data.size
            num_symbols = len(captcha_symbols)
            captcha_length = output_size // num_symbols
            
            if output_size % num_symbols != 0:
                print(f"Error: Output size {output_size} is not divisible by num_symbols {num_symbols}")
                exit(1)
            
            predictions = output_data.reshape((1, captcha_length, num_symbols))

        # Decode prediction
        captcha_text = decode_predictions(captcha_symbols, predictions)[0]

        # Store result for later sorting
        results.append(captcha_text)
        
        if args.verbose:
            print(f'Classified {img_file}: {captcha_text}')
        else:
            # Show progress
            if len(results) % 10 == 0:
                print(f"Processed {len(results)} images...")
    
    # Sort results alphanumerically and write to file
    print(f"\nSorting and saving {len(results)} results to {args.output}...")
    results.sort()
    
    with open(args.output, 'w') as output_file:
        for captcha_text in results:
            output_file.write(f"{captcha_text}\n")
    
    print(f"Done! Results saved to {args.output}")


if __name__ == '__main__':
    main()