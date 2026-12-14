import { useEffect, useState } from 'react';
import {
  Check,
  CloudDownload,
  FileText,
  FolderSearch,
  Loader2,
  LogOut,
  Search,
} from 'lucide-react';
import {
  DriveFileSummary,
  getWorkspaceAccessToken,
  initWorkspaceAuth,
  listGoogleDriveResearchFiles,
  pullAllGoogleDocsFromDrive,
  pullDriveFileAsCorpusDocument,
  signInWithGoogleWorkspace,
  signOutGoogleWorkspace,
  WorkspaceAuthUser,
} from '../lib/googleWorkspaceAuth';
import { CorpusDocument } from '../lib/localFinetune';

interface GoogleDriveConnectorProps {
  onImportDocuments: (docs: CorpusDocument[]) => void;
}

export function GoogleDriveConnector({ onImportDocuments }: GoogleDriveConnectorProps) {
  const [needsAuth, setNeedsAuth] = useState(true);
  const [user, setUser] = useState<WorkspaceAuthUser | null>(null);
  const [isLoggingIn, setIsLoggingIn] = useState(false);
  const [authError, setAuthError] = useState<string | null>(null);

  const [includeDrivePapers, setIncludeDrivePapers] = useState(true);
  const [isPullingAll, setIsPullingAll] = useState(false);
  const [pullProgress, setPullProgress] = useState<{
    loaded: number;
    total: number;
    currentName: string;
  } | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  // Drive file browser state
  const [browserOpen, setBrowserOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [driveFiles, setDriveFiles] = useState<DriveFileSummary[]>([]);
  const [selectedDriveIds, setSelectedDriveIds] = useState<Set<string>>(new Set());
  const [loadingFiles, setLoadingFiles] = useState(false);
  const [importingSelected, setImportingSelected] = useState(false);

  useEffect(() => {
    const unsubscribe = initWorkspaceAuth(
      (authUser) => {
        setUser(authUser);
        setNeedsAuth(false);
      },
      () => {
        setUser(null);
        setNeedsAuth(true);
      },
    );
    return () => unsubscribe();
  }, []);

  async function handleSignIn() {
    setIsLoggingIn(true);
    setAuthError(null);
    setStatusMessage(null);
    try {
      const result = await signInWithGoogleWorkspace();
      setUser(result.user);
      setNeedsAuth(false);
      setStatusMessage('Connected to Google Drive and Google Docs (read-only).');
    } catch (err) {
      setAuthError(
        err instanceof Error
          ? err.message
          : 'Unable to complete Google sign-in. Allow popups and try again.',
      );
    } finally {
      setIsLoggingIn(false);
    }
  }

  async function handleSignOut() {
    await signOutGoogleWorkspace();
    setUser(null);
    setNeedsAuth(true);
    setDriveFiles([]);
    setBrowserOpen(false);
    setStatusMessage(null);
  }

  async function handlePullAllDocs() {
    const token = getWorkspaceAccessToken();
    if (!token) {
      setNeedsAuth(true);
      return;
    }

    setIsPullingAll(true);
    setAuthError(null);
    setStatusMessage(null);
    setPullProgress({ loaded: 0, total: 0, currentName: 'Scanning Google Drive...' });

    try {
      const docs = await pullAllGoogleDocsFromDrive(token, {
        includeDrivePapers,
        maxDocs: 100,
        onProgress: (loaded, total, currentName) => {
          setPullProgress({ loaded, total, currentName });
        },
      });

      if (docs.length === 0) {
        setStatusMessage('No matching Google Docs or research papers were found in your Drive.');
      } else {
        onImportDocuments(docs);
        setStatusMessage(
          `Pulled ${docs.length} document${docs.length === 1 ? '' : 's'} from Google Drive into your fine-tuning corpus.`,
        );
      }
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : 'Failed to pull Google Docs.');
      if (!getWorkspaceAccessToken()) {
        setNeedsAuth(true);
      }
    } finally {
      setIsPullingAll(false);
      setPullProgress(null);
    }
  }

  async function handleLoadDriveList(query = searchQuery) {
    const token = getWorkspaceAccessToken();
    if (!token) {
      setNeedsAuth(true);
      return;
    }
    setLoadingFiles(true);
    setAuthError(null);
    try {
      const { files } = await listGoogleDriveResearchFiles(token, {
        search: query,
        onlyDocs: !includeDrivePapers,
        pageSize: 40,
      });
      setDriveFiles(files);
      setBrowserOpen(true);
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : 'Unable to list Google Drive files.');
      if (!getWorkspaceAccessToken()) {
        setNeedsAuth(true);
      }
    } finally {
      setLoadingFiles(false);
    }
  }

  function toggleDriveFileSelection(id: string) {
    setSelectedDriveIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }

  async function handleImportSelectedDriveFiles() {
    const token = getWorkspaceAccessToken();
    if (!token) {
      setNeedsAuth(true);
      return;
    }
    const chosen = driveFiles.filter((f) => selectedDriveIds.has(f.id));
    if (chosen.length === 0) return;

    setImportingSelected(true);
    setAuthError(null);
    try {
      const imported: CorpusDocument[] = [];
      for (const file of chosen) {
        const doc = await pullDriveFileAsCorpusDocument(token, file);
        if (doc.content.trim().length > 0) imported.push(doc);
      }
      if (imported.length > 0) {
        onImportDocuments(imported);
        setStatusMessage(
          `Imported ${imported.length} selected file${imported.length === 1 ? '' : 's'} from Google Drive.`,
        );
        setSelectedDriveIds(new Set());
      }
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : 'Failed to import selected Drive files.');
    } finally {
      setImportingSelected(false);
    }
  }

  return (
    <div className="bg-slate-50/70 border border-slate-200 rounded-xl p-4 flex flex-col justify-between gap-3">
      <div className="space-y-1.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
            <CloudDownload className="h-4 w-4 text-blue-600 shrink-0" aria-hidden="true" />
            <span>Google Docs &amp; Drive Library</span>
          </div>
          {!needsAuth && user && (
            <button
              type="button"
              onClick={handleSignOut}
              className="inline-flex items-center gap-1 text-xs font-medium text-slate-500 hover:text-slate-800 transition-colors"
            >
              <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Sign Out</span>
            </button>
          )}
        </div>
        <p className="text-xs text-slate-500 leading-relaxed">
          Pull all of your Google Docs, research papers (PDF), and Markdown notes directly from
          Google Drive with read-only permission.
        </p>
      </div>

      {needsAuth ? (
        <div className="space-y-3 pt-1">
          <button
            type="button"
            onClick={handleSignIn}
            disabled={isLoggingIn}
            className="gsi-material-button inline-flex items-center justify-center gap-2.5 w-full sm:w-auto px-4 py-2.5 bg-white border border-slate-300 hover:bg-slate-50 hover:border-slate-400 text-slate-800 text-sm font-medium rounded-lg transition-colors disabled:opacity-60 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600"
          >
            <span className="gsi-material-button-icon h-4 w-4 shrink-0" aria-hidden="true">
              <svg
                version="1.1"
                xmlns="http://www.w3.org/2000/svg"
                viewBox="0 0 48 48"
                className="block h-4 w-4"
              >
                <path
                  fill="#EA4335"
                  d="M24 9.5c3.54 0 6.71 1.22 9.21 3.6l6.85-6.85C35.9 2.38 30.47 0 24 0 14.62 0 6.51 5.38 2.56 13.22l7.98 6.19C12.43 13.72 17.74 9.5 24 9.5z"
                />
                <path
                  fill="#4285F4"
                  d="M46.98 24.55c0-1.57-.15-3.09-.38-4.55H24v9.02h12.94c-.58 2.96-2.26 5.48-4.78 7.18l7.73 6c4.51-4.18 7.09-10.36 7.09-17.65z"
                />
                <path
                  fill="#FBBC05"
                  d="M10.53 28.59c-.48-1.45-.76-2.99-.76-4.59s.27-3.14.76-4.59l-7.98-6.19C.92 16.46 0 20.12 0 24c0 3.88.92 7.54 2.56 10.78l7.97-6.19z"
                />
                <path
                  fill="#34A853"
                  d="M24 48c6.48 0 11.93-2.13 15.89-5.81l-7.73-6c-2.15 1.45-4.92 2.3-8.16 2.3-6.26 0-11.57-4.22-13.47-9.91l-7.98 6.19C6.51 42.62 14.62 48 24 48z"
                />
                <path fill="none" d="M0 0h48v48H0z" />
              </svg>
            </span>
            <span className="gsi-material-button-contents">
              {isLoggingIn ? 'Connecting to Google...' : 'Sign in with Google'}
            </span>
          </button>

          <p className="text-[11px] text-slate-500">
            Access tokens stay in browser memory only and are never saved to local storage.
          </p>
        </div>
      ) : (
        <div className="space-y-3">
          <div className="text-xs text-slate-600 flex items-center gap-1.5">
            <Check className="h-3.5 w-3.5 text-emerald-600 shrink-0" aria-hidden="true" />
            <span className="truncate">
              Signed in as <span className="font-medium text-slate-900">{user?.email || user?.displayName}</span>
            </span>
          </div>

          <label className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer">
            <input
              type="checkbox"
              checked={includeDrivePapers}
              onChange={(e) => setIncludeDrivePapers(e.target.checked)}
              className="rounded border-slate-300 text-blue-600 focus:ring-blue-600"
            />
            <span>Include PDF research papers &amp; Markdown files alongside Google Docs</span>
          </label>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handlePullAllDocs}
              disabled={isPullingAll}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-lg transition-colors disabled:opacity-60"
            >
              {isPullingAll ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
              ) : (
                <CloudDownload className="h-3.5 w-3.5" aria-hidden="true" />
              )}
              <span>{isPullingAll ? 'Pulling Library...' : 'Pull All Google Docs'}</span>
            </button>

            <button
              type="button"
              onClick={() => handleLoadDriveList()}
              disabled={loadingFiles}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded-lg transition-colors"
            >
              {loadingFiles ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
              ) : (
                <FolderSearch className="h-3.5 w-3.5" aria-hidden="true" />
              )}
              <span>Browse Drive Files</span>
            </button>
          </div>

          {pullProgress && (
            <div className="text-xs text-blue-700 bg-blue-50 border border-blue-200 rounded-lg px-3 py-2">
              <div className="flex items-center justify-between gap-2 font-medium">
                <span className="truncate">{pullProgress.currentName}</span>
                {pullProgress.total > 0 && (
                  <span className="tabular-nums shrink-0">
                    {pullProgress.loaded} / {pullProgress.total}
                  </span>
                )}
              </div>
            </div>
          )}

          {browserOpen && (
            <div className="bg-white border border-slate-200 rounded-lg p-3 space-y-2.5">
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  handleLoadDriveList(searchQuery);
                }}
                className="flex items-center gap-2"
              >
                <div className="relative flex-1">
                  <Search
                    className="h-3.5 w-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2"
                    aria-hidden="true"
                  />
                  <input
                    type="search"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    placeholder="Search Drive docs & papers..."
                    aria-label="Search Google Drive files"
                    className="w-full pl-8 pr-2.5 py-1.5 text-xs bg-slate-50 border border-slate-200 rounded-md focus:outline-none focus:border-blue-500"
                  />
                </div>
                <button
                  type="submit"
                  className="px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded-md"
                >
                  Search
                </button>
              </form>

              <div className="max-h-44 overflow-y-auto divide-y divide-slate-100 border border-slate-100 rounded-md">
                {driveFiles.length === 0 ? (
                  <div className="p-3 text-xs text-slate-500 text-center">
                    No matching files found in Drive.
                  </div>
                ) : (
                  driveFiles.map((file) => {
                    const checked = selectedDriveIds.has(file.id);
                    const isDoc = file.mimeType === 'application/vnd.google-apps.document';
                    return (
                      <label
                        key={file.id}
                        className="flex items-center gap-2.5 px-2.5 py-2 text-xs hover:bg-slate-50 cursor-pointer"
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => toggleDriveFileSelection(file.id)}
                          className="rounded border-slate-300 text-blue-600"
                        />
                        <FileText className="h-3.5 w-3.5 text-slate-400 shrink-0" aria-hidden="true" />
                        <span className="flex-1 truncate font-medium text-slate-800">
                          {file.name}
                        </span>
                        <span className="text-[11px] text-slate-400 shrink-0">
                          {isDoc ? 'Doc' : file.mimeType.includes('pdf') ? 'PDF' : 'Text'}
                        </span>
                      </label>
                    );
                  })
                )}
              </div>

              <div className="flex items-center justify-between gap-2 pt-1">
                <span className="text-[11px] text-slate-500 tabular-nums">
                  {selectedDriveIds.size} selected
                </span>
                <button
                  type="button"
                  onClick={handleImportSelectedDriveFiles}
                  disabled={selectedDriveIds.size === 0 || importingSelected}
                  className="px-3 py-1.5 text-xs font-medium text-white bg-blue-600 hover:bg-blue-700 rounded-md disabled:opacity-50"
                >
                  {importingSelected
                    ? 'Importing...'
                    : `Import Selected (${selectedDriveIds.size})`}
                </button>
              </div>
            </div>
          )}
        </div>
      )}

      {statusMessage && (
        <p className="text-xs text-emerald-700 bg-emerald-50 border border-emerald-200 rounded-lg px-3 py-2">
          {statusMessage}
        </p>
      )}
      {authError && (
        <p className="text-xs text-rose-700 bg-rose-50 border border-rose-200 rounded-lg px-3 py-2">
          {authError}
        </p>
      )}
    </div>
  );
}
