import { NextRequest, NextResponse } from 'next/server';
import { LinkedInBrowserAgent } from '@/lib/careers/auto-apply/browser/linkedin-browser-agent';

export async function POST(req: NextRequest) {
  try {
    const body = await req.json();
    const { action = 'open', jobTitle, targetUrl, keepOpen = true } = body;

    const events: Array<{ type: string; message: string }> = [];

    const agent = new LinkedInBrowserAgent();
    const summary = await agent.run({
      action,
      jobTitle,
      targetUrl,
      keepOpen,
      onEvent: (event) => {
        events.push({ type: event.type, message: event.message });
      },
    });

    return NextResponse.json({
      success: true,
      summary,
      events,
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    return NextResponse.json({ success: false, error: message }, { status: 500 });
  }
}
