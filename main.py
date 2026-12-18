from vllm import LLM, SamplingParams

MODEL_ID = "google/gemma-4-26B-A4B-it"


def main() -> None:
    llm = LLM(model=MODEL_ID)
    sampling_params = SamplingParams(temperature=0.7, max_tokens=256)
    messages = [{"role": "user", "content": "Explain what vLLM is in two sentences."}]
    outputs = llm.chat(messages, sampling_params=sampling_params)
    print(outputs[0].outputs[0].text)


if __name__ == "__main__":
    main()
