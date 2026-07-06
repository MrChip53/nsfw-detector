package main

import (
	"encoding/json"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"log"
	"net/http"
	"os"

	"github.com/nfnt/resize"
	"github.com/yalue/onnxruntime_go"
)

var session *onnxruntime_go.DynamicAdvancedSession

var classes = []string{"Drawing", "Hentai", "Neutral", "Porn", "Sexy"}

func predictImageHandler(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed. Use POST.", http.StatusMethodNotAllowed)
		return
	}

	file, _, err := r.FormFile("image")
	if err != nil {
		http.Error(w, "Failed to read 'image' form-data key", http.StatusBadRequest)
		return
	}
	defer file.Close()

	img, _, err := image.Decode(file)
	if err != nil {
		http.Error(w, "Invalid image format. Please upload a JPEG or PNG.", http.StatusBadRequest)
		return
	}

	resizedImg := resize.Resize(224, 224, img, resize.Bilinear)

	tensorData := make([]float32, 224*224*3)
	idx := 0
	for y := 0; y < 224; y++ {
		for x := 0; x < 224; x++ {
			r, g, b, _ := resizedImg.At(x, y).RGBA()

			tensorData[idx] = float32(r) / 65535.0
			tensorData[idx+1] = float32(g) / 65535.0
			tensorData[idx+2] = float32(b) / 65535.0
			idx += 3
		}
	}

	inputShape := onnxruntime_go.NewShape(1, 224, 224, 3)
	inputTensor, err := onnxruntime_go.NewTensor(inputShape, tensorData)
	if err != nil {
		http.Error(w, fmt.Sprintf("Failed to construct input tensor: %v", err), http.StatusInternalServerError)
		return
	}
	defer inputTensor.Destroy()

	outputShape := onnxruntime_go.NewShape(1, 5)
	outputTensor, err := onnxruntime_go.NewEmptyTensor[float32](outputShape)
	if err != nil {
		http.Error(w, fmt.Sprintf("Failed to construct output tensor: %v", err), http.StatusInternalServerError)
		return
	}
	defer outputTensor.Destroy()

	err = session.Run(
		[]onnxruntime_go.ArbitraryTensor{inputTensor},
		[]onnxruntime_go.ArbitraryTensor{outputTensor},
	)
	if err != nil {
		http.Error(w, fmt.Sprintf("Inference engine error: %v", err), http.StatusInternalServerError)
		return
	}

	outputData := outputTensor.GetData()
	results := make(map[string]float32)
	for i, className := range classes {
		results[className] = outputData[i]
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(results)
}

func main() {
	libPath := os.Getenv("ONNX_LIB_PATH")
	if libPath == "" {
		libPath = "./libonnxruntime.so"
	}
	onnxruntime_go.SetSharedLibraryPath(libPath)

	err := onnxruntime_go.InitializeEnvironment()
	if err != nil {
		log.Fatalf("Critical: ONNX Engine failed to initialize: %v", err)
	}
	defer onnxruntime_go.DestroyEnvironment()

	inputNames := []string{"input"}
	outputNames := []string{"prediction"}

	session, err = onnxruntime_go.NewDynamicAdvancedSession("nsfw_model.onnx", inputNames, outputNames, nil)
	if err != nil {
		log.Fatalf("Critical: Failed to load nsfw_model.onnx structure. Check if input/output name keys match. Error: %v", err)
	}
	defer session.Destroy()

	http.HandleFunc("/scan", predictImageHandler)
	fmt.Println("Go Server up and running on http://localhost:8080")
	log.Fatal(http.ListenAndServe(":8080", nil))
}
