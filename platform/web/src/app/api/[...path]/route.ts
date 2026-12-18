import { NextRequest, NextResponse } from 'next/server';

export const dynamic = 'force-dynamic';
export const runtime = 'nodejs';

async function forward(req: NextRequest, context: { params: { path: string[] } }) {
  const origin = (process.env.BACKEND_ORIGIN || 'http://127.0.0.1:8000').replace(/\/+$/, '');
  const path = (context.params?.path || []).join('/');
  const search = req.nextUrl.search || '';
  const targetUrl = `${origin}/api/${path}${search}`;

  const headers = new Headers();
  const contentType = req.headers.get('content-type');
  if (contentType) headers.set('content-type', contentType);
  const accept = req.headers.get('accept');
  if (accept) headers.set('accept', accept);

  const method = req.method.toUpperCase();
  const hasBody = method !== 'GET' && method !== 'HEAD';
  const body = hasBody ? await req.arrayBuffer() : undefined;

  try {
    const upstream = await fetch(targetUrl, {
      method,
      headers,
      body,
      cache: 'no-store',
    });

    const respHeaders = new Headers();
    const upType = upstream.headers.get('content-type');
    if (upType) respHeaders.set('content-type', upType);

    const payload = await upstream.arrayBuffer();
    return new NextResponse(payload, {
      status: upstream.status,
      headers: respHeaders,
    });
  } catch (err: any) {
    return NextResponse.json(
      { detail: `Backend proxy error (${targetUrl}): ${err?.message || 'unreachable'}` },
      { status: 502 }
    );
  }
}

export async function GET(req: NextRequest, context: { params: { path: string[] } }) {
  return forward(req, context);
}

export async function POST(req: NextRequest, context: { params: { path: string[] } }) {
  return forward(req, context);
}

export async function PUT(req: NextRequest, context: { params: { path: string[] } }) {
  return forward(req, context);
}

export async function PATCH(req: NextRequest, context: { params: { path: string[] } }) {
  return forward(req, context);
}

export async function DELETE(req: NextRequest, context: { params: { path: string[] } }) {
  return forward(req, context);
}
