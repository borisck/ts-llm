/**
 * OpenAPI 3.1 description of the OpenAI-compatible HTTP routes.
 * Served at GET /openapi.json. Keep in sync with openapi.yaml.
 */

export const OPENAPI = {
  openapi: "3.1.0",
  info: {
    title: "ts-llm",
    version: "0.0.1",
    description:
      "OpenAI-compatible HTTP API for ts-llm. One loaded GGUF, batch-1 inference, single-flight queue. Temperature 0 is greedy (the identity path).",
  },
  paths: {
    "/v1/models": {
      get: {
        operationId: "listModels",
        summary: "List the loaded model",
        responses: {
          "200": {
            description: "A one-element model list.",
            content: {
              "application/json": {
                schema: { $ref: "#/components/schemas/ModelList" },
              },
            },
          },
        },
      },
    },
    "/v1/completions": {
      post: {
        operationId: "createCompletion",
        summary: "Raw prompt completion (CLI --prompt)",
        requestBody: {
          required: true,
          content: {
            "application/json": {
              schema: { $ref: "#/components/schemas/CompletionRequest" },
            },
          },
        },
        responses: {
          "200": {
            description: "Completion, or SSE if stream is true.",
            content: {
              "application/json": {
                schema: { $ref: "#/components/schemas/CompletionResponse" },
              },
              "text/event-stream": {
                schema: { type: "string" },
              },
            },
          },
          "400": { $ref: "#/components/responses/Error" },
        },
      },
    },
    "/v1/chat/completions": {
      post: {
        operationId: "createChatCompletion",
        summary: "ChatML completion (CLI --system / --interactive)",
        requestBody: {
          required: true,
          content: {
            "application/json": {
              schema: { $ref: "#/components/schemas/ChatCompletionRequest" },
            },
          },
        },
        responses: {
          "200": {
            description: "Chat completion, or SSE if stream is true.",
            content: {
              "application/json": {
                schema: { $ref: "#/components/schemas/ChatCompletionResponse" },
              },
              "text/event-stream": {
                schema: { type: "string" },
              },
            },
          },
          "400": { $ref: "#/components/responses/Error" },
        },
      },
    },
    "/openapi.json": {
      get: {
        operationId: "getOpenApi",
        summary: "This OpenAPI document",
        responses: {
          "200": {
            description: "OpenAPI 3.1 JSON.",
            content: {
              "application/json": {
                schema: { type: "object" },
              },
            },
          },
        },
      },
    },
  },
  components: {
    schemas: {
      ChatMessage: {
        type: "object",
        required: ["role", "content"],
        properties: {
          role: { type: "string", enum: ["system", "user", "assistant"] },
          content: { type: "string" },
        },
      },
      CompletionRequest: {
        type: "object",
        required: ["prompt"],
        properties: {
          model: { type: "string" },
          prompt: { type: "string" },
          max_tokens: { type: "integer", minimum: 0, default: 16 },
          temperature: { type: "number", minimum: 0, default: 0 },
          top_k: { type: "integer", minimum: 0, default: 0 },
          seed: { type: "integer", default: 0 },
          stop: {
            oneOf: [
              { type: "string" },
              { type: "array", items: { type: "string" } },
            ],
          },
          stream: { type: "boolean", default: false },
        },
      },
      ChatCompletionRequest: {
        type: "object",
        required: ["messages"],
        properties: {
          model: { type: "string" },
          messages: {
            type: "array",
            minItems: 1,
            items: { $ref: "#/components/schemas/ChatMessage" },
          },
          max_tokens: { type: "integer", minimum: 0, default: 16 },
          temperature: { type: "number", minimum: 0, default: 0 },
          top_k: { type: "integer", minimum: 0, default: 0 },
          seed: { type: "integer", default: 0 },
          stop: {
            oneOf: [
              { type: "string" },
              { type: "array", items: { type: "string" } },
            ],
          },
          stream: { type: "boolean", default: false },
          enable_thinking: {
            type: "boolean",
            default: true,
            description: "Qwen3 thinking. false prefills an empty <think> block (CLI --no-think).",
          },
        },
      },
      Usage: {
        type: "object",
        required: ["prompt_tokens", "completion_tokens", "total_tokens"],
        properties: {
          prompt_tokens: { type: "integer" },
          completion_tokens: { type: "integer" },
          total_tokens: { type: "integer" },
        },
      },
      CompletionResponse: {
        type: "object",
        required: ["id", "object", "created", "model", "choices", "usage"],
        properties: {
          id: { type: "string" },
          object: { type: "string", const: "text_completion" },
          created: { type: "integer" },
          model: { type: "string" },
          choices: {
            type: "array",
            items: {
              type: "object",
              required: ["index", "text", "finish_reason"],
              properties: {
                index: { type: "integer" },
                text: { type: "string" },
                finish_reason: { type: "string", enum: ["stop", "length"] },
              },
            },
          },
          usage: { $ref: "#/components/schemas/Usage" },
        },
      },
      ChatCompletionResponse: {
        type: "object",
        required: ["id", "object", "created", "model", "choices", "usage"],
        properties: {
          id: { type: "string" },
          object: { type: "string", const: "chat.completion" },
          created: { type: "integer" },
          model: { type: "string" },
          choices: {
            type: "array",
            items: {
              type: "object",
              required: ["index", "message", "finish_reason"],
              properties: {
                index: { type: "integer" },
                message: {
                  type: "object",
                  required: ["role", "content"],
                  properties: {
                    role: { type: "string", const: "assistant" },
                    content: { type: "string" },
                  },
                },
                finish_reason: { type: "string", enum: ["stop", "length"] },
              },
            },
          },
          usage: { $ref: "#/components/schemas/Usage" },
        },
      },
      ModelList: {
        type: "object",
        required: ["object", "data"],
        properties: {
          object: { type: "string", const: "list" },
          data: {
            type: "array",
            items: {
              type: "object",
              required: ["id", "object", "created", "owned_by"],
              properties: {
                id: { type: "string" },
                object: { type: "string", const: "model" },
                created: { type: "integer" },
                owned_by: { type: "string" },
              },
            },
          },
        },
      },
      ErrorBody: {
        type: "object",
        required: ["error"],
        properties: {
          error: {
            type: "object",
            required: ["message", "type"],
            properties: {
              message: { type: "string" },
              type: { type: "string" },
              code: { type: ["string", "null"] },
            },
          },
        },
      },
    },
    responses: {
      Error: {
        description: "OpenAI-shaped error.",
        content: {
          "application/json": {
            schema: { $ref: "#/components/schemas/ErrorBody" },
          },
        },
      },
    },
  },
} as const;
