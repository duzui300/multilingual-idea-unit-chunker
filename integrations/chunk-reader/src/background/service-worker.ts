import {
  fetchLocalOnnxChunk,
  fetchLocalOnnxHealth,
  parseOnnxChunkRequest,
  type OnnxChunkMessageResponse,
  type OnnxHealthMessageResponse
} from '../chunker/engines/local-onnx-chunker';
import {
  fetchChatCompletion,
  parseChatCompletionRequest,
  parseProxyCompletionRequest,
  type ChatCompletionRequest,
  type CompletionResponse
} from '../chunker/engines/openai-transport';
import { toErrorMessage } from '../chunker/utils/text';
import { getSettings } from '../utils/storage';

const MESSAGE_TOGGLE = 'chunk-reader:toggle';
const MESSAGE_STATE = 'chunk-reader:state';
const MESSAGE_COMPLETION = 'chunk-reader:completion';
const MESSAGE_ONNX_CHUNK = 'chunk-reader:onnx-chunk';
const MESSAGE_ONNX_HEALTH = 'chunk-reader:onnx-health';
const COMMAND_TOGGLE = 'toggle-chunk-reading';
const BADGE_COLOR = '#7c6cf0';

chrome.runtime.onInstalled.addListener(() => {
  void syncBadge();
});

chrome.runtime.onStartup.addListener(() => {
  void syncBadge();
});

// Keep the global badge accurate even when the active tab cannot host a
// content script (for example chrome://extensions), where the per-tab state
// message never arrives.
chrome.storage.onChanged.addListener((changes, areaName) => {
  if (areaName === 'local' && changes.settings) {
    void syncBadge();
  }
});

chrome.commands.onCommand.addListener((command) => {
  if (command !== COMMAND_TOGGLE) return;

  chrome.tabs.query({ active: true, lastFocusedWindow: true }, (tabs) => {
    const tab = tabs[0];
    if (!tab?.id) return;

    chrome.tabs.sendMessage(tab.id, { type: MESSAGE_TOGGLE }, () => {
      // Pages such as chrome:// do not host content scripts; ignore.
      void chrome.runtime.lastError;
    });
  });
});

chrome.runtime.onMessage.addListener((message: unknown, sender, sendResponse) => {
  if (!message || typeof message !== 'object') return;

  const record = message as Record<string, unknown>;

  if (record.type === MESSAGE_STATE) {
    updateBadge(sender.tab?.id, record.enabled === true);
    return;
  }

  if (record.type === MESSAGE_COMPLETION) {
    void handleCompletion(record.request, sender).then((response) => {
      sendResponse(response);
    });
    return true;
  }

  if (record.type === MESSAGE_ONNX_CHUNK) {
    void handleOnnxChunk(record.request).then((response) => {
      sendResponse(response);
    });
    return true;
  }

  if (record.type === MESSAGE_ONNX_HEALTH) {
    void handleOnnxHealth(record.baseUrl, sender).then((response) => {
      sendResponse(response);
    });
    return true;
  }
});

async function handleOnnxChunk(request: unknown): Promise<OnnxChunkMessageResponse> {
  const parsed = parseOnnxChunkRequest(request);
  if (!parsed) {
    return { ok: false, error: 'Invalid ONNX chunk request' };
  }

  try {
    const settings = await getSettings();
    const data = await fetchLocalOnnxChunk(settings.localOnnxConfig, parsed);
    return { ok: true, data };
  } catch (error) {
    return { ok: false, error: toErrorMessage(error) };
  }
}

async function handleOnnxHealth(
  requestedBaseUrl: unknown,
  sender: chrome.runtime.MessageSender
): Promise<OnnxHealthMessageResponse> {
  try {
    const settings = await getSettings();
    const baseUrl =
      !sender.tab && typeof requestedBaseUrl === 'string' && requestedBaseUrl.trim().length > 0
        ? requestedBaseUrl.trim()
        : settings.localOnnxConfig.baseUrl;
    const { data, latencyMs } = await fetchLocalOnnxHealth(
      baseUrl,
      settings.localOnnxConfig.timeoutMs
    );
    return { ok: true, data, latencyMs };
  } catch (error) {
    return { ok: false, error: toErrorMessage(error) };
  }
}

async function handleCompletion(
  request: unknown,
  sender: chrome.runtime.MessageSender
): Promise<CompletionResponse> {
  let resolved: ChatCompletionRequest | null = null;

  const proxy = parseProxyCompletionRequest(request);
  if (proxy) {
    const settings = await getSettings();
    resolved = {
      baseUrl: settings.openAIConfig.baseUrl,
      apiKey: settings.openAIConfig.apiKey,
      model: settings.openAIConfig.model,
      messages: proxy.messages,
      timeoutMs: proxy.timeoutMs ?? settings.openAIConfig.timeoutMs,
      temperature: proxy.temperature,
      maxTokens: proxy.maxTokens
    };
  } else if (!sender.tab) {
    resolved = parseChatCompletionRequest(request);
  }

  if (!resolved) {
    return { ok: false, error: 'Invalid completion request' };
  }

  try {
    const content = await fetchChatCompletion(resolved);
    return { ok: true, content };
  } catch (error) {
    return { ok: false, error: toErrorMessage(error) };
  }
}

function updateBadge(tabId: number | undefined, enabled: boolean): void {
  const details: chrome.action.BadgeTextDetails = { text: enabled ? 'ON' : '' };
  if (typeof tabId === 'number') details.tabId = tabId;
  chrome.action.setBadgeText(details, () => {
    void chrome.runtime.lastError;
  });

  if (!enabled) return;

  const colorDetails: chrome.action.BadgeBackgroundColorDetails = { color: BADGE_COLOR };
  if (typeof tabId === 'number') colorDetails.tabId = tabId;
  chrome.action.setBadgeBackgroundColor(colorDetails, () => {
    void chrome.runtime.lastError;
  });
}

async function syncBadge(): Promise<void> {
  try {
    const settings = await getSettings();
    updateBadge(undefined, settings.enabled);
  } catch (error) {
    console.warn('[Chunk Reader] Failed to sync badge:', toErrorMessage(error));
  }
}
