import { getApp, getApps, initializeApp } from 'firebase/app';
import {
  getAuth,
  GoogleAuthProvider,
  onAuthStateChanged,
  signInWithPopup,
  User,
} from 'firebase/auth';
import firebaseConfig from '../../firebase-applet-config.json';
import {
  CorpusDocument,
  estimateTokens,
  extractGoogleDocText,
  extractTextFromPdfBytes,
  parseObsidianMarkdown,
} from './localFinetune';

export const WORKSPACE_SCOPES = [
  'https://www.googleapis.com/auth/drive.readonly',
  'https://www.googleapis.com/auth/documents.readonly',
] as const;

const app = getApps().length > 0 ? getApp() : initializeApp(firebaseConfig);
const auth = getAuth(app);

const provider = new GoogleAuthProvider();
for (const scope of WORKSPACE_SCOPES) {
  provider.addScope(scope);
}

let isSigningIn = false;
// Strictly in-memory OAuth access token cache (never stored in localStorage/sessionStorage)
let cachedAccessToken: string | null = null;

export interface WorkspaceAuthUser {
  uid: string;
  displayName: string | null;
  email: string | null;
  photoURL: string | null;
}

function toAuthUser(user: User): WorkspaceAuthUser {
  return {
    uid: user.uid,
    displayName: user.displayName,
    email: user.email,
    photoURL: user.photoURL,
  };
}

export function initWorkspaceAuth(
  onAuthSuccess?: (user: WorkspaceAuthUser, token: string) => void,
  onAuthFailure?: () => void,
) {
  return onAuthStateChanged(auth, (user) => {
    if (user) {
      if (cachedAccessToken) {
        onAuthSuccess?.(toAuthUser(user), cachedAccessToken);
      } else if (!isSigningIn) {
        cachedAccessToken = null;
        onAuthFailure?.();
      }
    } else {
      cachedAccessToken = null;
      onAuthFailure?.();
    }
  });
}

export async function signInWithGoogleWorkspace(): Promise<{
  user: WorkspaceAuthUser;
  accessToken: string;
}> {
  try {
    isSigningIn = true;
    const result = await signInWithPopup(auth, provider);
    const credential = GoogleAuthProvider.credentialFromResult(result);
    if (!credential?.accessToken) {
      throw new Error(
        'Google sign-in completed, but no Drive/Docs access token was returned. Please re-authorize.',
      );
    }
    cachedAccessToken = credential.accessToken;
    return {
      user: toAuthUser(result.user),
      accessToken: cachedAccessToken,
    };
  } finally {
    isSigningIn = false;
  }
}

export function getWorkspaceAccessToken(): string | null {
  return cachedAccessToken;
}

export async function signOutGoogleWorkspace(): Promise<void> {
  await auth.signOut();
  cachedAccessToken = null;
}

export interface DriveFileSummary {
  id: string;
  name: string;
  mimeType: string;
  modifiedTime: string;
  size?: string;
}

export async function listGoogleDriveResearchFiles(
  accessToken: string,
  options?: { search?: string; onlyDocs?: boolean; pageSize?: number; pageToken?: string },
): Promise<{ files: DriveFileSummary[]; nextPageToken?: string }> {
  const mimeConditions = options?.onlyDocs
    ? "mimeType = 'application/vnd.google-apps.document'"
    : [
        "mimeType = 'application/vnd.google-apps.document'",
        "mimeType = 'application/pdf'",
        "mimeType = 'text/markdown'",
        "mimeType = 'text/plain'",
      ].join(' or ');

  const queryParts = [`(${mimeConditions})`, 'trashed = false'];
  if (options?.search && options.search.trim()) {
    const safeQuery = options.search.trim().replace(/['\\]/g, '');
    queryParts.push(`name contains '${safeQuery}'`);
  }

  const params = new URLSearchParams({
    q: queryParts.join(' and '),
    fields: 'nextPageToken, files(id, name, mimeType, modifiedTime, size)',
    orderBy: 'modifiedTime desc',
    pageSize: String(options?.pageSize ?? 50),
    includeItemsFromAllDrives: 'true',
    supportsAllDrives: 'true',
  });
  if (options?.pageToken) {
    params.set('pageToken', options.pageToken);
  }

  const res = await fetch(`https://www.googleapis.com/drive/v3/files?${params.toString()}`, {
    headers: { Authorization: `Bearer ${accessToken}` },
  });

  if (res.status === 401) {
    cachedAccessToken = null;
    throw new Error('Google Drive session expired. Please sign in with Google again.');
  }
  if (!res.ok) {
    const errBody = await res.json().catch(() => ({}));
    throw new Error(
      errBody?.error?.message || `Google Drive request failed (${res.status}).`,
    );
  }

  const data = (await res.json()) as {
    files?: DriveFileSummary[];
    nextPageToken?: string;
  };
  return {
    files: data.files || [],
    nextPageToken: data.nextPageToken,
  };
}

export async function pullDriveFileAsCorpusDocument(
  accessToken: string,
  file: DriveFileSummary,
): Promise<CorpusDocument> {
  const isGoogleDoc = file.mimeType === 'application/vnd.google-apps.document';
  const isPdf = file.mimeType === 'application/pdf';

  if (isGoogleDoc) {
    // Prefer structured Google Docs API so headings, paragraphs, and tables stay intact
    const docRes = await fetch(
      `https://docs.googleapis.com/v1/documents/${encodeURIComponent(file.id)}`,
      {
        headers: { Authorization: `Bearer ${accessToken}` },
      },
    );

    if (docRes.ok) {
      const docJson = await docRes.json();
      const extracted = extractGoogleDocText(docJson);
      const words = extracted.content.split(/\s+/).filter(Boolean).length;
      return {
        id: `gdoc-${file.id}`,
        title: extracted.title || file.name,
        source: 'google-docs',
        pathOrId: `drive://${file.id}`,
        mimeType: file.mimeType,
        selected: true,
        wordCount: words,
        estimatedTokens: estimateTokens(extracted.content),
        tags: ['google-docs'],
        wikilinks: [],
        headings: extracted.headings,
        content: extracted.content,
        excerpt: extracted.content.replace(/\s+/g, ' ').slice(0, 180),
        modifiedAt: file.modifiedTime || new Date().toISOString(),
      };
    }

    // Fallback to plain-text export via Drive API
    const exportRes = await fetch(
      `https://www.googleapis.com/drive/v3/files/${encodeURIComponent(file.id)}/export?mimeType=text/plain`,
      {
        headers: { Authorization: `Bearer ${accessToken}` },
      },
    );
    if (!exportRes.ok) {
      throw new Error(`Could not export Google Doc "${file.name}" (${exportRes.status}).`);
    }
    const text = (await exportRes.text()).trim();
    return {
      id: `gdoc-${file.id}`,
      title: file.name,
      source: 'google-docs',
      pathOrId: `drive://${file.id}`,
      mimeType: file.mimeType,
      selected: true,
      wordCount: text.split(/\s+/).filter(Boolean).length,
      estimatedTokens: estimateTokens(text),
      tags: ['google-docs'],
      wikilinks: [],
      headings: [],
      content: text,
      excerpt: text.replace(/\s+/g, ' ').slice(0, 180),
      modifiedAt: file.modifiedTime || new Date().toISOString(),
    };
  }

  // Non-Google-Doc Drive files (PDFs, Markdown, plain text research papers)
  const mediaRes = await fetch(
    `https://www.googleapis.com/drive/v3/files/${encodeURIComponent(file.id)}?alt=media`,
    {
      headers: { Authorization: `Bearer ${accessToken}` },
    },
  );
  if (!mediaRes.ok) {
    throw new Error(`Could not download "${file.name}" from Google Drive (${mediaRes.status}).`);
  }

  if (isPdf) {
    const buffer = await mediaRes.arrayBuffer();
    const extracted = extractTextFromPdfBytes(new Uint8Array(buffer), file.name);
    return {
      id: `gdrive-${file.id}`,
      title: file.name.replace(/\.pdf$/i, ''),
      source: 'google-drive',
      pathOrId: `drive://${file.id}`,
      mimeType: file.mimeType,
      selected: true,
      wordCount: extracted.split(/\s+/).filter(Boolean).length,
      estimatedTokens: estimateTokens(extracted),
      tags: ['google-drive', 'pdf-paper'],
      wikilinks: [],
      headings: [],
      content: extracted,
      excerpt: extracted.replace(/\s+/g, ' ').slice(0, 180),
      modifiedAt: file.modifiedTime || new Date().toISOString(),
    };
  }

  const rawText = await mediaRes.text();
  const parsed = parseObsidianMarkdown(rawText, file.name, 'google-drive');
  return {
    ...parsed,
    id: `gdrive-${file.id}`,
    pathOrId: `drive://${file.id}`,
    selected: true,
    tags: Array.from(new Set([...parsed.tags, 'google-drive'])),
    modifiedAt: file.modifiedTime || new Date().toISOString(),
  };
}

export async function pullAllGoogleDocsFromDrive(
  accessToken: string,
  options?: {
    includeDrivePapers?: boolean;
    maxDocs?: number;
    onProgress?: (loaded: number, total: number, currentName: string) => void;
  },
): Promise<CorpusDocument[]> {
  const maxDocs = options?.maxDocs ?? 100;
  const collectedFiles: DriveFileSummary[] = [];
  let pageToken: string | undefined;

  do {
    const page = await listGoogleDriveResearchFiles(accessToken, {
      onlyDocs: !options?.includeDrivePapers,
      pageSize: Math.min(50, maxDocs - collectedFiles.length),
      pageToken,
    });
    collectedFiles.push(...page.files);
    pageToken = page.nextPageToken;
  } while (pageToken && collectedFiles.length < maxDocs);

  const documents: CorpusDocument[] = [];
  for (let i = 0; i < collectedFiles.length; i += 1) {
    const file = collectedFiles[i];
    options?.onProgress?.(i + 1, collectedFiles.length, file.name);
    try {
      const doc = await pullDriveFileAsCorpusDocument(accessToken, file);
      if (doc.content.trim().length > 0) {
        documents.push(doc);
      }
    } catch {
      // Skip unreadable or empty files while continuing the full Drive sync
    }
  }

  return documents;
}
