import AnthropicBedrock from '@anthropic-ai/bedrock-sdk';
import Anthropic from '@anthropic-ai/sdk';
import { chromium, Browser, BrowserContext, Page } from 'playwright';
import { humanDelay } from './form-helpers';

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface LinkedInAgentOptions {
  /** Action to perform: 'open' just opens LinkedIn, 'search' searches jobs */
  action?: 'open' | 'search' | 'navigate';
  /** Job title to search for (used with action='search') */
  jobTitle?: string;
  /** Target URL to navigate to (used with action='navigate') */
  targetUrl?: string;
  /** Keep browser open after agent finishes */
  keepOpen?: boolean;
  /** Max turns for the AI agent loop */
  maxTurns?: number;
  /** Callback for agent events */
  onEvent?: (event: LinkedInAgentEvent) => void;
}

export interface LinkedInAgentEvent {
  type: 'status' | 'action' | 'snapshot' | 'error' | 'done';
  message: string;
  data?: unknown;
}

// ---------------------------------------------------------------------------
// Claude client factory
// ---------------------------------------------------------------------------

// eslint-disable-next-line @typescript-eslint/no-explicit-any
function createClient(): { client: any; model: string } {
  const bedrockToken = process.env.AWS_BEARER_TOKEN_BEDROCK;
  const anthropicKey = process.env.ANTHROPIC_API_KEY;

  if (bedrockToken) {
    const region = process.env.BEDROCK_AWS_REGION ?? 'us-east-1';
    return {
      client: new AnthropicBedrock({
        awsRegion: region,
        skipAuth: true,
        defaultHeaders: { Authorization: `Bearer ${bedrockToken}` },
      }),
      model: 'us.anthropic.claude-3-5-sonnet-20241022-v2:0',
    };
  }

  if (anthropicKey) {
    return {
      client: new Anthropic({ apiKey: anthropicKey }),
      model: 'claude-sonnet-4-20250514',
    };
  }

  throw new Error(
    'No Claude API credentials configured. Set ANTHROPIC_API_KEY or AWS_BEARER_TOKEN_BEDROCK.',
  );
}

// ---------------------------------------------------------------------------
// System prompt
// ---------------------------------------------------------------------------

function buildSystemPrompt(action: string, jobTitle?: string): string {
  return `You are a browser automation agent navigating LinkedIn.

## Your Goal
${action === 'search' ? `Search for "${jobTitle}" jobs on LinkedIn and browse the results.` : action === 'navigate' ? 'Navigate to the specified LinkedIn page.' : 'Open LinkedIn and explore the homepage. Report what you see.'}

## Tools
- browser_snapshot: Take an accessibility snapshot of the current page
- browser_click(text): Click an element by its visible text
- browser_fill(label, value): Fill an input field
- browser_scroll(direction): Scroll the page up or down
- browser_navigate(url): Navigate to a URL
- browser_wait(seconds): Wait for a specified number of seconds
- done(summary): Report completion with a summary of what was found

## Rules
1. Always start by taking a snapshot to understand the page.
2. If you encounter a login page, report it and stop — do NOT attempt to log in with credentials.
3. Be efficient — take snapshots only when needed.
4. After completing the goal, call done() with a summary.
5. If LinkedIn asks you to sign in, note it and call done().`;
}

// ---------------------------------------------------------------------------
// Tool definitions
// ---------------------------------------------------------------------------

const LINKEDIN_TOOLS = [
  {
    name: 'browser_snapshot',
    description: 'Take an accessibility snapshot of the current page.',
    input_schema: {
      type: 'object' as const,
      properties: {},
      required: [] as string[],
    },
  },
  {
    name: 'browser_click',
    description: 'Click an element by its visible text or accessible name.',
    input_schema: {
      type: 'object' as const,
      properties: {
        text: {
          type: 'string',
          description: 'The visible text of the element to click',
        },
      },
      required: ['text'],
    },
  },
  {
    name: 'browser_fill',
    description: 'Fill a text input field identified by its label.',
    input_schema: {
      type: 'object' as const,
      properties: {
        label: {
          type: 'string',
          description: 'The label or accessible name of the input field',
        },
        value: {
          type: 'string',
          description: 'The value to type into the field',
        },
      },
      required: ['label', 'value'],
    },
  },
  {
    name: 'browser_scroll',
    description: 'Scroll the page in a direction.',
    input_schema: {
      type: 'object' as const,
      properties: {
        direction: {
          type: 'string',
          enum: ['down', 'up'],
          description: 'Direction to scroll',
        },
      },
      required: ['direction'],
    },
  },
  {
    name: 'browser_navigate',
    description: 'Navigate to a specific URL.',
    input_schema: {
      type: 'object' as const,
      properties: {
        url: {
          type: 'string',
          description: 'The URL to navigate to',
        },
      },
      required: ['url'],
    },
  },
  {
    name: 'browser_wait',
    description: 'Wait for a specified number of seconds.',
    input_schema: {
      type: 'object' as const,
      properties: {
        seconds: {
          type: 'number',
          description: 'Number of seconds to wait (max 10)',
        },
      },
      required: ['seconds'],
    },
  },
  {
    name: 'done',
    description:
      'Report that the task is complete with a summary of what was found.',
    input_schema: {
      type: 'object' as const,
      properties: {
        summary: {
          type: 'string',
          description: 'Summary of what was found or accomplished',
        },
      },
      required: ['summary'],
    },
  },
];

// ---------------------------------------------------------------------------
// LinkedInBrowserAgent
// ---------------------------------------------------------------------------

export class LinkedInBrowserAgent {
  private browser: Browser | null = null;
  private context: BrowserContext | null = null;

  /**
   * Open LinkedIn in a headed browser and optionally perform actions with AI.
   */
  async run(options: LinkedInAgentOptions = {}): Promise<string> {
    const {
      action = 'open',
      jobTitle,
      targetUrl,
      keepOpen = false,
      maxTurns = 15,
      onEvent,
    } = options;

    const emit = (event: LinkedInAgentEvent) => onEvent?.(event);

    emit({ type: 'status', message: 'Launching headed browser...' });

    // Always launch headed so the user can see LinkedIn
    this.browser = await chromium.launch({
      headless: false,
      args: [
        '--no-sandbox',
        '--disable-setuid-sandbox',
        '--disable-dev-shm-usage',
      ],
    });

    this.context = await this.browser.newContext({
      userAgent:
        'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
      viewport: { width: 1280, height: 900 },
      locale: 'en-US',
    });

    const page = await this.context.newPage();

    try {
      // Navigate to LinkedIn
      const startUrl = targetUrl || 'https://www.linkedin.com';
      emit({ type: 'action', message: `Navigating to ${startUrl}` });
      await page.goto(startUrl, {
        waitUntil: 'domcontentloaded',
        timeout: 30_000,
      });
      await humanDelay(2000, 3000);

      emit({
        type: 'status',
        message: 'LinkedIn loaded. Starting AI agent loop...',
      });

      // Run AI agent loop
      const summary = await this.runAgentLoop({
        page,
        action,
        jobTitle,
        maxTurns,
        emit,
      });

      emit({ type: 'done', message: summary });

      if (keepOpen) {
        emit({
          type: 'status',
          message:
            'Browser kept open. Close it manually or call cleanup() when done.',
        });
      }

      return summary;
    } catch (error) {
      const errMsg = error instanceof Error ? error.message : String(error);
      emit({ type: 'error', message: `LinkedIn agent failed: ${errMsg}` });
      throw error;
    } finally {
      if (!keepOpen) {
        await this.cleanup();
      }
    }
  }

  /**
   * Clean up browser resources.
   */
  async cleanup(): Promise<void> {
    if (this.context) {
      await this.context.close();
      this.context = null;
    }
    if (this.browser) {
      await this.browser.close();
      this.browser = null;
    }
  }

  // -------------------------------------------------------------------------
  // AI agent loop
  // -------------------------------------------------------------------------

  private async runAgentLoop(params: {
    page: Page;
    action: string;
    jobTitle?: string;
    maxTurns: number;
    emit: (event: LinkedInAgentEvent) => void;
  }): Promise<string> {
    const { page, action, jobTitle, maxTurns, emit } = params;

    type ContentBlock = { type: string; [key: string]: unknown };
    type ToolUseBlock = {
      type: 'tool_use';
      id: string;
      name: string;
      input: Record<string, unknown>;
    };

    const { client, model } = createClient();
    const systemPrompt = buildSystemPrompt(action, jobTitle);

    // Take initial snapshot
    const initialSnapshot = await page
      .locator('body')
      .ariaSnapshot()
      .catch(() => '(page loading...)');

    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const messages: any[] = [
      {
        role: 'user',
        content: `LinkedIn is now open. Here is the current page accessibility snapshot:\n\n${initialSnapshot}\n\nProceed with the task.`,
      },
    ];

    for (let turn = 0; turn < maxTurns; turn++) {
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      const response = await (client.messages as any).create({
        model,
        max_tokens: 4096,
        system: systemPrompt,
        tools: LINKEDIN_TOOLS,
        messages,
      });

      const toolUseBlocks = (response.content as ContentBlock[]).filter(
        (block): block is ToolUseBlock => block.type === 'tool_use',
      );

      if (toolUseBlocks.length === 0) {
        // Agent finished without calling done — extract text response
        const textBlocks = (response.content as ContentBlock[]).filter(
          (b) => b.type === 'text',
        );
        return (
          (textBlocks[0]?.text as string) ||
          'LinkedIn page opened successfully.'
        );
      }

      messages.push({ role: 'assistant', content: response.content });

      const toolResults: {
        type: 'tool_result';
        tool_use_id: string;
        content: string;
      }[] = [];

      for (const toolUse of toolUseBlocks) {
        const input = toolUse.input;
        let result: string;

        try {
          switch (toolUse.name) {
            case 'browser_snapshot': {
              emit({ type: 'action', message: 'Taking page snapshot...' });
              await humanDelay(300, 600);
              result = await page
                .locator('body')
                .ariaSnapshot()
                .catch(() => '(empty page)');
              break;
            }

            case 'browser_click': {
              const text = String(input.text);
              emit({ type: 'action', message: `Clicking: "${text}"` });
              await humanDelay(200, 400);
              try {
                await page
                  .getByRole('button', { name: text, exact: false })
                  .first()
                  .click({ timeout: 5000 });
              } catch {
                try {
                  await page
                    .getByRole('link', { name: text, exact: false })
                    .first()
                    .click({ timeout: 5000 });
                } catch {
                  await page
                    .getByText(text, { exact: false })
                    .first()
                    .click({ timeout: 5000 });
                }
              }
              await humanDelay(1000, 2000);
              result = `Clicked "${text}"`;
              break;
            }

            case 'browser_fill': {
              const label = String(input.label);
              const value = String(input.value);
              emit({ type: 'action', message: `Filling "${label}": ${value}` });
              await humanDelay(200, 400);
              const inputEl = page
                .getByLabel(label, { exact: false })
                .first();
              try {
                await inputEl.click({ timeout: 3000 });
                await inputEl.fill(value);
              } catch {
                // Fallback: try placeholder-based lookup
                const placeholderEl = page
                  .getByPlaceholder(label, { exact: false })
                  .first();
                await placeholderEl.click({ timeout: 3000 });
                await placeholderEl.fill(value);
              }
              await humanDelay(200, 400);
              result = `Filled "${label}" with "${value}"`;
              break;
            }

            case 'browser_scroll': {
              const direction = String(input.direction);
              emit({ type: 'action', message: `Scrolling ${direction}` });
              await page.mouse.wheel(0, direction === 'down' ? 500 : -500);
              await humanDelay(500, 1000);
              result = `Scrolled ${direction}`;
              break;
            }

            case 'browser_navigate': {
              const url = String(input.url);
              emit({ type: 'action', message: `Navigating to ${url}` });
              await page.goto(url, {
                waitUntil: 'domcontentloaded',
                timeout: 30_000,
              });
              await humanDelay(1500, 2500);
              result = `Navigated to ${url}`;
              break;
            }

            case 'browser_wait': {
              const seconds = Math.min(Number(input.seconds) || 2, 10);
              emit({
                type: 'action',
                message: `Waiting ${seconds} seconds...`,
              });
              await new Promise((r) => setTimeout(r, seconds * 1000));
              result = `Waited ${seconds} seconds`;
              break;
            }

            case 'done': {
              const summary = String(input.summary);
              return summary;
            }

            default:
              result = `Unknown tool: ${toolUse.name}`;
          }
        } catch (error) {
          const errMsg =
            error instanceof Error ? error.message : String(error);
          result = `Tool error (${toolUse.name}): ${errMsg}`;
          emit({ type: 'error', message: result });
        }

        toolResults.push({
          type: 'tool_result',
          tool_use_id: toolUse.id,
          content: result,
        });
      }

      messages.push({ role: 'user', content: toolResults });
    }

    return `Agent completed after ${maxTurns} turns. LinkedIn is open in the browser.`;
  }
}

// ---------------------------------------------------------------------------
// CLI entry point — run directly with: npx tsx lib/careers/auto-apply/browser/linkedin-browser-agent.ts
// ---------------------------------------------------------------------------

const isMainModule =
  typeof require !== 'undefined' &&
  require.main === module;

if (isMainModule) {
  const args = process.argv.slice(2);
  const action = (args[0] as 'open' | 'search' | 'navigate') || 'open';
  const jobTitle = args[1];

  const agent = new LinkedInBrowserAgent();
  agent
    .run({
      action,
      jobTitle,
      keepOpen: true,
      onEvent: (event) => {
        const prefix =
          event.type === 'error'
            ? '❌'
            : event.type === 'done'
              ? '✅'
              : event.type === 'action'
                ? '🔧'
                : 'ℹ️';
        console.log(`${prefix} [${event.type}] ${event.message}`);
      },
    })
    .then((summary) => {
      console.log('\n--- Summary ---');
      console.log(summary);
      console.log('\nBrowser is open. Press Ctrl+C to close.');
    })
    .catch((err) => {
      console.error('Failed:', err.message);
      process.exit(1);
    });
}
