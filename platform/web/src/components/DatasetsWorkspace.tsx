'use client';

import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  CheckCircle2,
  Copy,
  Database,
  Download,
  FileCode2,
  FileUp,
  GitBranch,
  GitCompare,
  Hash,
  Layers,
  Plus,
  RefreshCw,
  Search,
  Sparkles,
  AlertTriangle,
} from 'lucide-react';
import { api } from '@/lib/api';
import type {
  DatasetDiffResponse,
  DatasetIngestResponse,
  DatasetSummaryItem,
  DatasetValidationResponse,
  DatasetVersionDetail,
  DatasetVersionSummary,
  PlotlyFigure,
  SequenceRecordAnalytics,
} from '@/lib/types';
import { EpistemicBadge, ProvenanceBadge } from './EpistemicBadge';
import { PlotlyChart } from './PlotlyChart';

type DatasetSubTab = 'explorer' | 'ingest' | 'diff' | 'rocrate';

interface DatasetsWorkspaceProps {
  onInspectElsigNode?: (nodeId: string) => void;
}

const DEMO_PROTEIN_FASTA = `>sp|P0DTC2|SPIKE_SARS2 Spike glycoprotein OS=Severe acute respiratory syndrome coronavirus 2 OX=2697049 GN=S PE=1 SV=1
MFVFLVLLPLVSSQCVNLTTRTQLPPAYTNSFTRGVYYPDKVFRSSVLHSTQDLFLPFFSNVTWFHAIHVSGTNGTKRFDNPVLPFNDGVYFASTEKSNIIRGWIFGTTLDSKTQSLLIVNNATNVVIKVCEFQFCNDPFLGVYYHKNNKSWMESEFRVYSSANNCTFEYVSQPFLMDLEGKQGNFKNLREFVFKNIDGYFKIYSKHTPINLVRDLPQGFSALEPLVDLPIGINITRFQTLLALHRSYLTPGDSSSGWTAGAAAYYVGYLQPRTFLLKYNENGTITDAVDCALDPLSETKCTLKSFTVEKGIYQTSNFRVQPTESIVRFPNITNLCPFGEVFNATRFASVYAWNRKRISNCVADYSVLYNSASFSTFKCYGVSPTKLNDLCFTNVYADSFVIRGDEVRQIAPGQTGKIADYNYKLPDDFTGCVIAWNSNNLDSKVGGNYNYLYRLFRKSNLKPFERDISTEIYQAGSTPCNGVEGFNCYFPLQSYGFQPTNGVGYQPYRVVVLSFELLHAPATVCGPKKSTNLVKNKCVNFNFNGLTGTGVLTESNKKFLPFQQFGRDIADTTDAVRDPQTLEILDITPCSFGGVSVITPGTNTSNQVAVLYQDVNCTEVPVAIHADQLTPTWRVYSTGSNVFQTRAGCLIGAEHVNNSYECDIPIGAGICASYQTQTNSPRRARSVASQSIIAYTMSLGAENSVAYSNNSIAIPTNFTISVTTEILPVSMTKTSVDCTMYICGDSTECSNLLLQYGSFCTQLNRALTGIAVEQDKNTQEVFAQVKQIYKTPPIKDFGGFNFSQILPDPSKPSKRSFIEDLLFNKVTLADAGFIKQYGDCLGDIAARDLICAQKFNGLTVLPPLLTDEMIAQYTSALLAGTITSGWTFGAGAALQIPFAMQMAYRFNGIGVTQNVLYENQKLIANQFNSAIGKIQDSLSSTASALGKLQDVVNQNAQALNTLVKQLSSNFGAISSVLNDILSRLDKVEAEVQIDRLITGRLQSLQTYVTQQLIRAAEIRASANLAATKMSECVLGQSKRVDFCGKGYHLMSFPQSAPHGVVFLHVTYVPAQEKNFTTAPAICHDGKAHFPREGVFVSNGTHWFVTQRNFYEPQIITTDNTFVSGNCDVVIGIVNNTVYDPLQPELDSFKEELDKYFKNHTSPDVDLGDISGINASVVNIQKEIDRLNEVAKNLNESLIDLQELGKYEQYIKWPWYIWLGFIAGLIAIVMVTIMLCCMTSCCSCLKGCCSCGSCCKFDEDDSEPVLKGVKLHYT
>sp|P01308|INS_HUMAN Insulin OS=Homo sapiens OX=9606 GN=INS PE=1 SV=1
MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQVGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN
>sp|P69905|HBA_HUMAN Hemoglobin subunit alpha OS=Homo sapiens OX=9606 GN=HBA1 PE=1 SV=2
MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR
>sp|P68871|HBB_HUMAN Hemoglobin subunit beta OS=Homo sapiens OX=9606 GN=HBB PE=1 SV=2
MVHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLDNLKGTFATLSELHCDKLHVDPENFRLLGNVLVCVLAHHFGKEFTPPVQAAYQKVVAGVANALAHKYH`;

function buildFallbackCharts(
  records: SequenceRecordAnalytics[],
  composition: Record<string, number>,
  alphabet: string
): {
  composition_bar: PlotlyFigure;
  length_histogram: PlotlyFigure;
  property_scatter: PlotlyFigure;
} {
  const compEntries = Object.entries(composition || {}).sort((a, b) => b[1] - a[1]);
  const composition_bar: PlotlyFigure = {
    data: [
      {
        type: 'bar',
        x: compEntries.map(([k]) => k),
        y: compEntries.map(([, v]) => (v <= 1 ? v * 100 : v)),
        marker: { color: '#22d3ee' },
        hovertemplate: 'Residue %{x}: %{y:.2f}%<extra></extra>',
      },
    ],
    layout: {
      title: { text: `${alphabet.toUpperCase()} Residue Composition (%)`, font: { size: 12, color: '#e2e8f0' } },
      xaxis: { title: 'Symbol' },
      yaxis: { title: 'Frequency (%)' },
    },
  };

  const length_histogram: PlotlyFigure = {
    data: [
      {
        type: 'histogram',
        x: records.map((r) => r.length),
        marker: { color: '#34d399', line: { color: '#050811', width: 1 } },
        hovertemplate: 'Length Bin: %{x}<br>Count: %{y}<extra></extra>',
      },
    ],
    layout: {
      title: { text: 'Sequence Length Distribution', font: { size: 12, color: '#e2e8f0' } },
      xaxis: { title: 'Sequence Length (aa / nt)' },
      yaxis: { title: 'Record Count' },
    },
  };

  const isProtein = alphabet.toLowerCase() === 'protein';
  const property_scatter: PlotlyFigure = {
    data: [
      {
        type: 'scatter',
        mode: 'markers',
        x: records.map((r) => (isProtein ? r.molecular_weight_da ?? r.length * 110 : r.length)),
        y: records.map((r) =>
          isProtein ? r.isoelectric_point ?? r.shannon_entropy : r.gc_percent ?? r.shannon_entropy
        ),
        text: records.map((r) => `${r.record_id}<br>GRAVY: ${r.gravy ?? 'N/A'}<br>Entropy: ${r.shannon_entropy.toFixed(3)}`),
        marker: {
          size: 10,
          color: records.map((r) => r.shannon_entropy),
          colorscale: 'Viridis',
          colorbar: { title: 'Entropy', thickness: 10 },
          line: { color: 'rgba(255,255,255,0.35)', width: 1 },
        },
        hovertemplate: '<b>%{text}</b><br>X: %{x:.1f}<br>Y: %{y:.2f}<extra></extra>',
      },
    ],
    layout: {
      title: {
        text: isProtein
          ? 'Physicochemical Landscape: Molecular Weight (Da) vs Isoelectric Point (pI)'
          : 'Sequence Length vs GC Content / Shannon Entropy',
        font: { size: 12, color: '#e2e8f0' },
      },
      xaxis: { title: isProtein ? 'Molecular Weight (Da)' : 'Length (nt)' },
      yaxis: { title: isProtein ? 'Isoelectric Point (pI)' : 'GC% / Entropy' },
    },
  };

  return { composition_bar, length_histogram, property_scatter };
}

export const DatasetsWorkspace: React.FC<DatasetsWorkspaceProps> = ({ onInspectElsigNode }) => {
  const [subTab, setSubTab] = useState<DatasetSubTab>('explorer');
  const [datasets, setDatasets] = useState<DatasetSummaryItem[]>([]);
  const [loadingList, setLoadingList] = useState(true);
  const [listError, setListError] = useState<string | null>(null);

  const [selectedDatasetId, setSelectedDatasetId] = useState<string | null>(null);
  const [versions, setVersions] = useState<DatasetVersionSummary[]>([]);
  const [selectedVersionId, setSelectedVersionId] = useState<string | null>(null);
  const [versionDetail, setVersionDetail] = useState<DatasetVersionDetail | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [recordSearch, setRecordSearch] = useState('');

  // Ingest & Validate state
  const [fastaText, setFastaText] = useState<string>(DEMO_PROTEIN_FASTA);
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [alphabetHint, setAlphabetHint] = useState<string>('auto');
  const [dsName, setDsName] = useState<string>('Curated Reference Protein Panel');
  const [dsOrganism, setDsOrganism] = useState<string>('');
  const [dsLicense, setDsLicense] = useState<string>('CC BY 4.0');
  const [dsSourceUri, setDsSourceUri] = useState<string>('https://www.uniprot.org/');
  const [parentDatasetId, setParentDatasetId] = useState<string>('');
  const [changeNote, setChangeNote] = useState<string>('Initial Biopython-validated snapshot');

  const [validationResult, setValidationResult] = useState<DatasetValidationResponse | null>(null);
  const [validating, setValidating] = useState(false);
  const [ingesting, setIngesting] = useState(false);
  const [ingestResult, setIngestResult] = useState<DatasetIngestResponse | null>(null);
  const [ingestError, setIngestError] = useState<string | null>(null);

  // Diff state
  const [diffFrom, setDiffFrom] = useState<string>('');
  const [diffTo, setDiffTo] = useState<string>('');
  const [diffResult, setDiffResult] = useState<DatasetDiffResponse | null>(null);
  const [diffLoading, setDiffLoading] = useState(false);
  const [diffError, setDiffError] = useState<string | null>(null);

  // RO-Crate state
  const [rocrateJson, setRocrateJson] = useState<Record<string, unknown> | null>(null);
  const [loadingRocrate, setLoadingRocrate] = useState(false);
  const [copiedCrate, setCopiedCrate] = useState(false);

  const loadCatalog = useCallback(async (preferredDatasetId?: string) => {
    setLoadingList(true);
    setListError(null);
    try {
      const list = await api.listDatasets();
      setDatasets(list);
      if (preferredDatasetId) {
        setSelectedDatasetId(preferredDatasetId);
      } else if (list.length > 0) {
        setSelectedDatasetId((prev) => prev || list[0].dataset_id);
      }
    } catch (err: any) {
      setListError(err?.message || 'Failed to load versioned datasets');
    } finally {
      setLoadingList(false);
    }
  }, []);

  useEffect(() => {
    void loadCatalog();
  }, [loadCatalog]);

  // Load version history when selected dataset changes
  useEffect(() => {
    if (!selectedDatasetId) return;
    let cancelled = false;
    api
      .getDatasetVersions(selectedDatasetId)
      .then((vers) => {
        if (cancelled) return;
        setVersions(vers);
        if (vers.length > 0) {
          const latest = vers[vers.length - 1];
          setSelectedVersionId(latest.version_id);
          setDiffFrom(vers[0].version_id);
          setDiffTo(latest.version_id);
        } else {
          setSelectedVersionId(null);
        }
      })
      .catch(() => {
        if (!cancelled) setVersions([]);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedDatasetId]);

  // Load full version analytics
  useEffect(() => {
    if (!selectedDatasetId || !selectedVersionId) return;
    let cancelled = false;
    setLoadingDetail(true);
    api
      .getDatasetVersionDetail(selectedDatasetId, selectedVersionId)
      .then((detail) => {
        if (!cancelled) setVersionDetail(detail);
      })
      .catch(() => {
        if (!cancelled) setVersionDetail(null);
      })
      .finally(() => {
        if (!cancelled) setLoadingDetail(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedDatasetId, selectedVersionId]);

  // Load RO-Crate when switching to rocrate tab
  useEffect(() => {
    if (subTab !== 'rocrate' || !selectedDatasetId || !selectedVersionId) return;
    let cancelled = false;
    setLoadingRocrate(true);
    api
      .getDatasetRoCrate(selectedDatasetId, selectedVersionId)
      .then((doc) => {
        if (!cancelled) setRocrateJson(doc);
      })
      .catch(() => {
        if (!cancelled) setRocrateJson(null);
      })
      .finally(() => {
        if (!cancelled) setLoadingRocrate(false);
      });
    return () => {
      cancelled = true;
    };
  }, [subTab, selectedDatasetId, selectedVersionId]);

  const handleValidate = async () => {
    setValidating(true);
    setIngestError(null);
    try {
      const res = await api.validateFasta(fastaText, alphabetHint);
      setValidationResult(res);
    } catch (err: any) {
      setIngestError(err?.message || 'Validation failed');
    } finally {
      setValidating(false);
    }
  };

  const handleIngest = async () => {
    setIngesting(true);
    setIngestError(null);
    setIngestResult(null);
    try {
      let res: DatasetIngestResponse;
      if (uploadFile) {
        const fd = new FormData();
        fd.append('file', uploadFile);
        if (dsName.trim() && !parentDatasetId) fd.append('name', dsName.trim());
        if (dsOrganism.trim()) fd.append('organism', dsOrganism.trim());
        fd.append('source_license', dsLicense.trim() || 'Unspecified');
        fd.append('source_uri', dsSourceUri.trim());
        if (parentDatasetId) fd.append('parent_dataset_id', parentDatasetId);
        fd.append('alphabet_hint', alphabetHint);
        fd.append('change_note', changeNote.trim() || 'File ingest');
        res = await api.ingestDatasetFile(fd);
      } else {
        res = await api.ingestDataset({
          fasta_text: fastaText,
          name: parentDatasetId ? undefined : dsName.trim() || 'Untitled Sequence Dataset',
          organism: dsOrganism.trim() || undefined,
          source_license: dsLicense.trim() || 'Unspecified',
          source_uri: dsSourceUri.trim(),
          parent_dataset_id: parentDatasetId || null,
          alphabet_hint: alphabetHint,
          change_note: changeNote.trim() || 'Immutable snapshot ingest',
        });
      }
      setIngestResult(res);
      setValidationResult(res.validation);
      await loadCatalog(res.dataset.dataset_id);
      setSelectedVersionId(res.version.version_id);
    } catch (err: any) {
      setIngestError(err?.message || 'Failed to ingest dataset');
    } finally {
      setIngesting(false);
    }
  };

  const handleLoadSample = async (kind: 'sars2' | 'mtb_amr') => {
    setIngestError(null);
    try {
      const sample = await api.legacyGetSampleFasta(kind);
      setUploadFile(null);
      setFastaText(sample.fasta_text);
      setDsName(kind === 'sars2' ? 'SARS-CoV-2 Spike Blind Panel' : 'Mtb rpoB AMR Panel');
      setChangeNote(`Loaded sample FASTA (${sample.filename})`);
    } catch (err: any) {
      setIngestError(err?.message || 'Unable to load sample FASTA');
    }
  };

  const handleRunDiff = async () => {
    if (!selectedDatasetId || !diffFrom || !diffTo) return;
    setDiffLoading(true);
    setDiffError(null);
    try {
      const res = await api.diffDatasetVersions(selectedDatasetId, diffFrom, diffTo);
      setDiffResult(res);
    } catch (err: any) {
      setDiffError(err?.message || 'Failed to compute version diff');
    } finally {
      setDiffLoading(false);
    }
  };

  const handleDownloadRoCrate = () => {
    if (!rocrateJson) return;
    const blob = new Blob([JSON.stringify(rocrateJson, null, 2)], {
      type: 'application/ld+json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `ro-crate-metadata_${selectedVersionId || 'dataset'}.jsonld`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  const activeDataset = datasets.find((d) => d.dataset_id === selectedDatasetId) || null;

  const resolvedFigures = useMemo(() => {
    if (!versionDetail) return null;
    const serverFigs = versionDetail.plotly_figures || versionDetail.charts || {};
    const fallback = buildFallbackCharts(
      versionDetail.records || [],
      versionDetail.summary_metrics?.composition || {},
      versionDetail.detected_alphabet || 'protein'
    );
    return {
      composition_bar: serverFigs.composition_bar || fallback.composition_bar,
      length_histogram: serverFigs.length_histogram || fallback.length_histogram,
      property_scatter: serverFigs.property_scatter || fallback.property_scatter,
    };
  }, [versionDetail]);

  const filteredRecords = useMemo(() => {
    const recs = versionDetail?.records || [];
    const q = recordSearch.trim().toLowerCase();
    if (!q) return recs;
    return recs.filter(
      (r) =>
        r.record_id.toLowerCase().includes(q) ||
        (r.accession || '').toLowerCase().includes(q) ||
        (r.organism || '').toLowerCase().includes(q) ||
        (r.gene_name || '').toLowerCase().includes(q)
    );
  }, [versionDetail, recordSearch]);

  return (
    <div className="space-y-4 workspace-enter">
      {/* Header Row */}
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <div className="flex items-center gap-2 flex-wrap">
            <span className="text-[10px] font-mono uppercase tracking-[0.18em] text-sky-400">
              Biopython Sequence Parsing &amp; Content-Addressed Versioning
            </span>
            <EpistemicBadge status="COMPUTATIONAL_VERIFIED" />
            <ProvenanceBadge source="RO-Crate 1.1 JSON-LD / W3C PROV-O" license="SHA-256 Immutable" />
          </div>
          <h1 className="font-serif text-3xl text-slate-50 tracking-tight mt-1">
            Sequence Data Infrastructure &amp; Versioning Studio
          </h1>
        </div>

        {/* Sub-tab Controls */}
        <div className="flex flex-wrap items-center gap-1 p-1 rounded-xl bg-[#0c101b] border border-white/[0.08]">
          {(
            [
              { id: 'explorer', label: 'Catalog & Analytics', icon: Database },
              { id: 'ingest', label: 'Validate & Ingest', icon: Plus },
              { id: 'diff', label: 'Version Diff', icon: GitCompare },
              { id: 'rocrate', label: 'RO-Crate 1.1', icon: FileCode2 },
            ] as const
          ).map((t) => {
            const Icon = t.icon;
            return (
              <button
                key={t.id}
                type="button"
                onClick={() => setSubTab(t.id)}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-mono transition-all ${
                  subTab === t.id
                    ? 'bg-cyan-500/18 text-cyan-200 border border-cyan-400/35'
                    : 'text-slate-400 hover:text-slate-100 border border-transparent'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                {t.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Scope Boundary Notice */}
      <div className="px-3.5 py-2 rounded-xl bg-sky-500/8 border border-sky-500/20 text-[11px] text-sky-200/90 flex items-center justify-between gap-3 flex-wrap">
        <span>
          <strong>Strict Scientific Scope:</strong> Biopython FASTA parsing, alphabet validation, header metadata extraction, descriptive physicochemical statistics, immutable SHA-256 snapshots, structural diffing, and RO-Crate 1.1 provenance manifests.
        </span>
        <span className="font-mono text-[10px] text-sky-300 tabular-nums">
          {datasets.length} REGISTERED DATASETS
        </span>
      </div>

      {/* SUB-TAB 1: CATALOG & DESCRIPTIVE ANALYTICS */}
      {subTab === 'explorer' && (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
          {/* Left Rail: Versioned Dataset Catalog */}
          <div className="xl:col-span-4 space-y-3">
            <div className="surface-panel rounded-2xl p-3.5 space-y-2.5">
              <div className="flex items-center justify-between">
                <h2 className="text-xs font-mono uppercase tracking-wider text-slate-300">
                  Versioned Dataset Catalog
                </h2>
                <button
                  type="button"
                  onClick={() => void loadCatalog()}
                  className="p-1.5 rounded-lg bg-white/[0.04] hover:bg-white/[0.1] text-slate-300 border border-white/[0.08]"
                  title="Refresh Catalog"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                </button>
              </div>

              {loadingList && (
                <div className="py-8 text-center text-xs font-mono text-cyan-400 animate-pulse">
                  QUERYING VERSIONED DATASETS...
                </div>
              )}
              {listError && (
                <div className="p-2.5 rounded-xl bg-rose-500/10 border border-rose-500/25 text-xs font-mono text-rose-300">
                  {listError}
                </div>
              )}

              <div className="space-y-2 max-h-[340px] overflow-y-auto pr-0.5">
                {datasets.map((ds) => {
                  const active = ds.dataset_id === selectedDatasetId;
                  const sha = ds.latest_content_sha256 || ds.latest_sha256 || '';
                  const alpha = ds.latest_alphabet || ds.detected_alphabet || 'auto';
                  return (
                    <button
                      key={ds.dataset_id}
                      type="button"
                      onClick={() => setSelectedDatasetId(ds.dataset_id)}
                      className={`w-full text-left p-3 rounded-xl border transition-all ${
                        active
                          ? 'bg-cyan-500/10 border-cyan-400/40'
                          : 'bg-[#111726]/65 border-white/[0.06] hover:border-white/[0.14]'
                      }`}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <span className="text-sm font-semibold text-slate-100 leading-snug">
                          {ds.name}
                        </span>
                        <span className="px-1.5 py-0.5 rounded bg-sky-500/15 text-sky-300 border border-sky-500/30 text-[10px] font-mono uppercase shrink-0">
                          {alpha}
                        </span>
                      </div>
                      <div className="text-[11px] text-slate-400 mt-0.5 truncate">{ds.organism}</div>
                      <div className="flex items-center justify-between gap-2 mt-2 text-[10px] font-mono text-slate-400 tabular-nums">
                        <span className="inline-flex items-center gap-1">
                          <GitBranch className="w-3 h-3 text-cyan-400" />
                          {ds.version_count} ver • {ds.latest_record_count ?? 0} seqs
                        </span>
                        {sha && (
                          <span className="inline-flex items-center gap-1 text-emerald-300">
                            <Hash className="w-2.5 h-2.5" />
                            {sha.slice(0, 10)}
                          </span>
                        )}
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Chronological Version History Timeline */}
            <div className="surface-panel rounded-2xl p-3.5 space-y-2.5">
              <div className="flex items-center justify-between">
                <h2 className="text-xs font-mono uppercase tracking-wider text-slate-300 flex items-center gap-1.5">
                  <Layers className="w-3.5 h-3.5 text-cyan-400" />
                  Immutable Version History
                </h2>
                <span className="text-[10px] font-mono text-slate-500 tabular-nums">
                  {versions.length} snapshots
                </span>
              </div>

              <div className="space-y-2 max-h-[300px] overflow-y-auto">
                {versions.map((ver) => {
                  const active = ver.version_id === selectedVersionId;
                  return (
                    <div
                      key={ver.version_id}
                      onClick={() => setSelectedVersionId(ver.version_id)}
                      className={`cursor-pointer p-2.5 rounded-xl border transition-all ${
                        active
                          ? 'bg-emerald-500/10 border-emerald-400/40'
                          : 'bg-[#070b15] border-white/[0.06] hover:border-white/[0.15]'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-mono text-xs font-semibold text-emerald-300 tabular-nums">
                          v{ver.version_number} • {ver.record_count} records
                        </span>
                        <span className="font-mono text-[10px] text-slate-500 tabular-nums">
                          {ver.created_at?.slice(0, 10)}
                        </span>
                      </div>
                      <p className="text-[11px] text-slate-300 mt-1">{ver.change_note}</p>
                      <div className="flex items-center justify-between gap-2 mt-1.5 text-[10px] font-mono">
                        <span className="text-cyan-300/90 truncate" title={ver.content_sha256}>
                          sha256:{ver.content_sha256.slice(0, 16)}…
                        </span>
                        {ver.elsig_node_id && onInspectElsigNode && (
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              onInspectElsigNode(ver.elsig_node_id!);
                            }}
                            className="text-violet-300 hover:underline shrink-0"
                          >
                            ELSIG →
                          </button>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Right Workspace: Descriptive Analytics Plotly Suite + Per-Sequence Table */}
          <div className="xl:col-span-8 space-y-4">
            {loadingDetail ? (
              <div className="surface-panel rounded-2xl p-12 text-center text-xs font-mono text-cyan-400 animate-pulse">
                COMPUTING BIOPYTHON DESCRIPTIVE ANALYTICS &amp; PLOTLY FIGURES...
              </div>
            ) : versionDetail ? (
              <>
                {/* Version Summary KPI Strip */}
                <div className="surface-panel rounded-2xl p-4 space-y-3">
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div>
                      <div className="flex items-center gap-2 flex-wrap">
                        <h2 className="text-base font-semibold text-slate-100">
                          {activeDataset?.name} — Snapshot v{versionDetail.version_number}
                        </h2>
                        <span className="px-2 py-0.5 rounded bg-emerald-500/12 text-emerald-300 border border-emerald-500/30 font-mono text-[10px]">
                          sha256:{versionDetail.content_sha256.slice(0, 14)}
                        </span>
                      </div>
                      <p className="text-xs text-slate-400 mt-0.5">
                        {activeDataset?.organism} • License: {activeDataset?.source_license || 'Unspecified'}
                      </p>
                    </div>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() => setSubTab('rocrate')}
                        className="px-2.5 py-1 rounded-lg bg-white/[0.04] hover:bg-cyan-500/15 hover:text-cyan-200 border border-white/[0.08] text-[10px] font-mono text-slate-300"
                      >
                        Inspect RO-Crate 1.1
                      </button>
                    </div>
                  </div>

                  <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2">
                    {[
                      { label: 'Records', value: versionDetail.record_count.toLocaleString() },
                      {
                        label: 'Total Residues',
                        value: (versionDetail.summary_metrics?.total_residues ?? 0).toLocaleString(),
                      },
                      {
                        label: 'Mean Length',
                        value: (versionDetail.summary_metrics?.mean_length ?? 0).toFixed(1),
                      },
                      {
                        label: 'Shannon H',
                        value: `${(versionDetail.summary_metrics?.mean_shannon_entropy ?? 0).toFixed(3)} b`,
                      },
                      {
                        label:
                          versionDetail.detected_alphabet === 'protein' ? 'Mean MW' : 'Mean GC%',
                        value:
                          versionDetail.detected_alphabet === 'protein'
                            ? versionDetail.summary_metrics?.mean_molecular_weight_da != null
                              ? `${(versionDetail.summary_metrics.mean_molecular_weight_da / 1000).toFixed(1)} kDa`
                              : 'N/A'
                            : versionDetail.summary_metrics?.mean_gc_percent != null
                            ? `${versionDetail.summary_metrics.mean_gc_percent.toFixed(1)}%`
                            : 'N/A',
                      },
                      {
                        label: 'Mean GRAVY',
                        value:
                          versionDetail.summary_metrics?.mean_gravy != null
                            ? versionDetail.summary_metrics.mean_gravy.toFixed(3)
                            : 'N/A',
                      },
                    ].map((kpi) => (
                      <div
                        key={kpi.label}
                        className="p-2.5 rounded-xl bg-[#070b15] border border-white/[0.06]"
                      >
                        <div className="text-[9px] font-mono uppercase text-slate-500">
                          {kpi.label}
                        </div>
                        <div className="text-sm font-mono font-semibold text-cyan-200 tabular-nums mt-0.5">
                          {kpi.value}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Plotly Descriptive Charts */}
                {resolvedFigures && (
                  <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                    <div className="surface-panel rounded-2xl p-3">
                      <PlotlyChart figure={resolvedFigures.composition_bar} height={290} />
                    </div>
                    <div className="surface-panel rounded-2xl p-3">
                      <PlotlyChart figure={resolvedFigures.length_histogram} height={290} />
                    </div>
                    <div className="lg:col-span-2 surface-panel rounded-2xl p-3">
                      <PlotlyChart figure={resolvedFigures.property_scatter} height={300} />
                    </div>
                  </div>
                )}

                {/* Per-Sequence Metadata Table */}
                <div className="surface-panel rounded-2xl p-4 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h3 className="text-xs font-mono uppercase tracking-wider text-slate-300">
                      Per-Sequence Biopython Metadata &amp; SHA-256 Digest Ledger ({filteredRecords.length})
                    </h3>
                    <div className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg bg-[#070b15] border border-white/[0.08]">
                      <Search className="w-3.5 h-3.5 text-slate-400" />
                      <input
                        type="text"
                        value={recordSearch}
                        onChange={(e) => setRecordSearch(e.target.value)}
                        placeholder="Filter accession, gene, organism..."
                        className="bg-transparent text-xs font-mono text-slate-200 placeholder-slate-500 outline-none w-52"
                      />
                    </div>
                  </div>

                  <div className="overflow-x-auto max-h-72 rounded-xl border border-white/[0.06] bg-[#070b15]">
                    <table className="w-full text-left text-[11px] font-mono">
                      <thead className="sticky top-0 bg-[#0c101b] text-[10px] uppercase text-slate-400 border-b border-white/[0.06]">
                        <tr>
                          <th className="px-3 py-2">Record / Accession</th>
                          <th className="px-3 py-2">Organism / Gene</th>
                          <th className="px-3 py-2">Len</th>
                          <th className="px-3 py-2">MW (kDa)</th>
                          <th className="px-3 py-2">pI / GC%</th>
                          <th className="px-3 py-2">GRAVY</th>
                          <th className="px-3 py-2">Entropy</th>
                          <th className="px-3 py-2">SHA-256</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-white/[0.04] tabular-nums text-slate-300">
                        {filteredRecords.slice(0, 120).map((rec) => (
                          <tr key={`${rec.record_id}-${rec.sequence_sha256}`} className="hover:bg-white/[0.03]">
                            <td className="px-3 py-1.5">
                              <div className="text-cyan-300 font-semibold truncate max-w-[180px]" title={rec.record_id}>
                                {rec.accession || rec.record_id}
                              </div>
                              <div className="text-[10px] text-slate-500">{rec.database}</div>
                            </td>
                            <td className="px-3 py-1.5">
                              <div className="truncate max-w-[170px]" title={rec.organism}>
                                {rec.organism || 'Unspecified'}
                              </div>
                              {rec.gene_name && (
                                <span className="text-[10px] text-emerald-300">GN={rec.gene_name}</span>
                              )}
                            </td>
                            <td className="px-3 py-1.5">{rec.length}</td>
                            <td className="px-3 py-1.5">
                              {rec.molecular_weight_da != null
                                ? (rec.molecular_weight_da / 1000).toFixed(1)
                                : '—'}
                            </td>
                            <td className="px-3 py-1.5">
                              {rec.isoelectric_point != null
                                ? rec.isoelectric_point.toFixed(2)
                                : rec.gc_percent != null
                                ? `${rec.gc_percent.toFixed(1)}%`
                                : '—'}
                            </td>
                            <td className="px-3 py-1.5">
                              {rec.gravy != null ? rec.gravy.toFixed(3) : '—'}
                            </td>
                            <td className="px-3 py-1.5 text-amber-300">
                              {rec.shannon_entropy.toFixed(3)}
                            </td>
                            <td className="px-3 py-1.5 text-slate-400" title={rec.sequence_sha256}>
                              {rec.sequence_sha256.slice(0, 10)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </>
            ) : (
              <div className="surface-panel rounded-2xl p-12 text-center text-xs font-mono text-slate-400">
                Select a dataset from the catalog or switch to &ldquo;Validate &amp; Ingest&rdquo; to register a new FASTA snapshot.
              </div>
            )}
          </div>
        </div>
      )}

      {/* SUB-TAB 2: VALIDATE & IMMUTABLE VERSION INGESTION */}
      {subTab === 'ingest' && (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
          <div className="xl:col-span-7 surface-panel rounded-2xl p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-slate-100">
                FASTA Input &amp; Biopython Dry-Run Validator
              </h2>
              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => void handleLoadSample('sars2')}
                  className="px-2 py-1 rounded-lg bg-white/[0.04] hover:bg-white/[0.1] border border-white/[0.08] text-[10px] font-mono text-cyan-300"
                >
                  Load Sample SARS-CoV-2
                </button>
                <button
                  type="button"
                  onClick={() => void handleLoadSample('mtb_amr')}
                  className="px-2 py-1 rounded-lg bg-white/[0.04] hover:bg-white/[0.1] border border-white/[0.08] text-[10px] font-mono text-emerald-300"
                >
                  Load Sample Mtb rpoB
                </button>
                <label className="cursor-pointer inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-cyan-500/15 hover:bg-cyan-500/25 border border-cyan-400/35 text-[10px] font-mono text-cyan-200">
                  <FileUp className="w-3 h-3" />
                  <span>{uploadFile ? uploadFile.name : 'Upload .fasta'}</span>
                  <input
                    type="file"
                    accept=".fasta,.fa,.faa,.fna,.txt"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0] || null;
                      setUploadFile(f);
                      if (f) {
                        f.text().then((txt) => setFastaText(txt));
                      }
                    }}
                  />
                </label>
              </div>
            </div>

            <textarea
              value={fastaText}
              onChange={(e) => {
                setFastaText(e.target.value);
                setUploadFile(null);
              }}
              rows={13}
              spellCheck={false}
              className="w-full p-3 rounded-xl bg-[#070b15] border border-white/[0.08] text-[11px] font-mono text-slate-200 focus:outline-none focus:border-cyan-400/45 leading-relaxed"
              placeholder=">sp|P01308|INS_HUMAN Insulin OS=Homo sapiens GN=INS&#10;MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKT..."
            />

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              <div>
                <label className="block text-[10px] font-mono uppercase text-slate-400 mb-1">
                  Append New Version to Existing Dataset (Optional)
                </label>
                <select
                  value={parentDatasetId}
                  onChange={(e) => setParentDatasetId(e.target.value)}
                  className="w-full px-2.5 py-2 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs font-mono text-slate-200 outline-none focus:border-cyan-400/45"
                >
                  <option value="">Create New Logical Dataset</option>
                  {datasets.map((d) => (
                    <option key={d.dataset_id} value={d.dataset_id}>
                      Append to: {d.name} (v{(d.latest_version_number ?? 0) + 1})
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-[10px] font-mono uppercase text-slate-400 mb-1">
                  Alphabet Constraint
                </label>
                <select
                  value={alphabetHint}
                  onChange={(e) => setAlphabetHint(e.target.value)}
                  className="w-full px-2.5 py-2 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs font-mono text-slate-200 outline-none focus:border-cyan-400/45"
                >
                  <option value="auto">Auto-detect (Protein / DNA / RNA)</option>
                  <option value="protein">Protein (IUPAC Amino Acids)</option>
                  <option value="dna">DNA (A/C/G/T)</option>
                  <option value="rna">RNA (A/C/G/U)</option>
                </select>
              </div>

              {!parentDatasetId && (
                <>
                  <div>
                    <label className="block text-[10px] font-mono uppercase text-slate-400 mb-1">
                      Dataset Title
                    </label>
                    <input
                      type="text"
                      value={dsName}
                      onChange={(e) => setDsName(e.target.value)}
                      className="w-full px-2.5 py-2 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs text-slate-200 outline-none focus:border-cyan-400/45"
                    />
                  </div>
                  <div>
                    <label className="block text-[10px] font-mono uppercase text-slate-400 mb-1">
                      Source License
                    </label>
                    <input
                      type="text"
                      value={dsLicense}
                      onChange={(e) => setDsLicense(e.target.value)}
                      className="w-full px-2.5 py-2 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs font-mono text-slate-200 outline-none focus:border-cyan-400/45"
                    />
                  </div>
                </>
              )}

              <div>
                <label className="block text-[10px] font-mono uppercase text-slate-400 mb-1">
                  Organism (Optional — auto-parsed from OS= tags)
                </label>
                <input
                  type="text"
                  value={dsOrganism}
                  onChange={(e) => setDsOrganism(e.target.value)}
                  placeholder="Auto-inferred from FASTA headers"
                  className="w-full px-2.5 py-2 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs text-slate-200 placeholder-slate-600 outline-none focus:border-cyan-400/45"
                />
              </div>
              <div>
                <label className="block text-[10px] font-mono uppercase text-slate-400 mb-1">
                  Version Change Note
                </label>
                <input
                  type="text"
                  value={changeNote}
                  onChange={(e) => setChangeNote(e.target.value)}
                  className="w-full px-2.5 py-2 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs text-slate-200 outline-none focus:border-cyan-400/45"
                />
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2 pt-1">
              <button
                type="button"
                disabled={validating}
                onClick={() => void handleValidate()}
                className="px-4 py-2 rounded-xl bg-white/[0.05] hover:bg-white/[0.1] border border-white/[0.12] text-xs font-mono text-slate-100 active:scale-[0.99] transition-all"
              >
                {validating ? 'VALIDATING...' : 'Dry-Run Validate (POST /validate)'}
              </button>
              <button
                type="button"
                disabled={ingesting}
                onClick={() => void handleIngest()}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-400/45 text-xs font-mono font-semibold text-cyan-100 active:scale-[0.99] transition-all"
              >
                <Sparkles className="w-3.5 h-3.5" />
                {ingesting ? 'COMMITTING SHA-256 SNAPSHOT...' : 'Commit Immutable Version & Register ELSIG'}
              </button>
            </div>

            {ingestError && (
              <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/30 text-xs font-mono text-rose-300">
                {ingestError}
              </div>
            )}
          </div>

          {/* Right: Live Validation & Ingestion Receipt */}
          <div className="xl:col-span-5 space-y-3">
            {ingestResult && (
              <div className="p-4 rounded-2xl bg-emerald-500/10 border border-emerald-500/30 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="inline-flex items-center gap-1.5 text-xs font-mono font-semibold text-emerald-300">
                    <CheckCircle2 className="w-4 h-4" />
                    IMMUTABLE VERSION PERSISTED
                  </span>
                  <button
                    type="button"
                    onClick={() => setSubTab('explorer')}
                    className="text-[11px] font-mono text-cyan-300 hover:underline"
                  >
                    View Analytics →
                  </button>
                </div>
                <div className="text-xs font-mono text-slate-200 space-y-1 tabular-nums">
                  <div>
                    Dataset: <span className="text-white">{ingestResult.dataset.name}</span> (v
                    {ingestResult.version.version_number})
                  </div>
                  <div>
                    SHA-256:{' '}
                    <span className="text-emerald-300 break-all">
                      {ingestResult.version.content_sha256}
                    </span>
                  </div>
                  {ingestResult.elsig_node_id && (
                    <div className="flex items-center justify-between pt-1">
                      <span>ELSIG Node: {ingestResult.elsig_node_id}</span>
                      {onInspectElsigNode && (
                        <button
                          type="button"
                          onClick={() => onInspectElsigNode(ingestResult.elsig_node_id!)}
                          className="text-violet-300 hover:underline"
                        >
                          Inspect in Graph →
                        </button>
                      )}
                    </div>
                  )}
                </div>
              </div>
            )}

            <div className="surface-panel rounded-2xl p-4 space-y-3">
              <h3 className="text-xs font-mono uppercase tracking-wider text-slate-300">
                Biopython Validation &amp; Fingerprint Telemetry
              </h3>

              {!validationResult ? (
                <div className="py-12 text-center text-xs font-mono text-slate-500">
                  Run &ldquo;Dry-Run Validate&rdquo; to inspect alphabet detection, header parsing, duplicate detection, and SHA-256 content hash prior to persistence.
                </div>
              ) : (
                <div className="space-y-3">
                  <div className="flex items-center justify-between">
                    <span
                      className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs font-mono font-semibold border ${
                        validationResult.valid
                          ? 'bg-emerald-500/12 text-emerald-300 border-emerald-500/30'
                          : 'bg-rose-500/12 text-rose-300 border-rose-500/30'
                      }`}
                    >
                      {validationResult.valid ? (
                        <CheckCircle2 className="w-3.5 h-3.5" />
                      ) : (
                        <AlertTriangle className="w-3.5 h-3.5" />
                      )}
                      {validationResult.valid ? 'VALID FASTA' : 'VALIDATION FAILED'}
                    </span>
                    <span className="font-mono text-xs text-sky-300 uppercase">
                      Alphabet: {validationResult.detected_alphabet}
                    </span>
                  </div>

                  <div className="p-2.5 rounded-xl bg-[#070b15] border border-white/[0.06] text-[10px] font-mono text-slate-300 break-all">
                    <span className="text-slate-500">CANONICAL SHA-256:</span>{' '}
                    <span className="text-cyan-300">{validationResult.content_sha256}</span>
                  </div>

                  <div className="grid grid-cols-3 gap-2 text-center font-mono tabular-nums">
                    <div className="p-2 rounded-xl bg-[#070b15] border border-white/[0.06]">
                      <div className="text-[9px] text-slate-500 uppercase">Records</div>
                      <div className="text-sm text-slate-100">{validationResult.record_count}</div>
                    </div>
                    <div className="p-2 rounded-xl bg-[#070b15] border border-white/[0.06]">
                      <div className="text-[9px] text-slate-500 uppercase">Duplicates</div>
                      <div className="text-sm text-amber-300">
                        {validationResult.duplicate_sequence_count}
                      </div>
                    </div>
                    <div className="p-2 rounded-xl bg-[#070b15] border border-white/[0.06]">
                      <div className="text-[9px] text-slate-500 uppercase">Mean H</div>
                      <div className="text-sm text-cyan-300">
                        {validationResult.summary_metrics?.mean_shannon_entropy?.toFixed(3) ?? '—'}
                      </div>
                    </div>
                  </div>

                  {validationResult.errors?.length > 0 && (
                    <div className="p-2.5 rounded-xl bg-rose-500/10 border border-rose-500/25 space-y-1">
                      <div className="text-[10px] font-mono uppercase text-rose-300">Errors</div>
                      {validationResult.errors.map((e, i) => (
                        <div key={i} className="text-[11px] font-mono text-rose-200">
                          • {e}
                        </div>
                      ))}
                    </div>
                  )}

                  {validationResult.warnings?.length > 0 && (
                    <div className="p-2.5 rounded-xl bg-amber-500/10 border border-amber-500/25 space-y-1">
                      <div className="text-[10px] font-mono uppercase text-amber-300">Warnings</div>
                      {validationResult.warnings.map((w, i) => (
                        <div key={i} className="text-[11px] font-mono text-amber-200">
                          • {w}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* SUB-TAB 3: VERSION DIFF VIEWER */}
      {subTab === 'diff' && (
        <div className="surface-panel rounded-2xl p-4 space-y-4">
          <div className="flex flex-wrap items-end gap-3">
            <div className="flex-1 min-w-[200px]">
              <label className="block text-[10px] font-mono uppercase text-slate-400 mb-1">
                Dataset
              </label>
              <select
                value={selectedDatasetId || ''}
                onChange={(e) => setSelectedDatasetId(e.target.value)}
                className="w-full px-3 py-2 rounded-xl bg-[#070b15] border border-white/[0.08] text-xs font-mono text-slate-200 outline-none"
              >
                {datasets.map((d) => (
                  <option key={d.dataset_id} value={d.dataset_id}>
                    {d.name} ({d.version_count} versions)
                  </option>
                ))}
              </select>
            </div>
            <div className="min-w-[160px]">
              <label className="block text-[10px] font-mono uppercase text-slate-400 mb-1">
                Baseline (From)
              </label>
              <select
                value={diffFrom}
                onChange={(e) => setDiffFrom(e.target.value)}
                className="w-full px-3 py-2 rounded-xl bg-[#070b15] border border-white/[0.08] text-xs font-mono text-slate-200 outline-none"
              >
                {versions.map((v) => (
                  <option key={v.version_id} value={v.version_id}>
                    v{v.version_number} ({v.content_sha256.slice(0, 8)})
                  </option>
                ))}
              </select>
            </div>
            <div className="min-w-[160px]">
              <label className="block text-[10px] font-mono uppercase text-slate-400 mb-1">
                Target (To)
              </label>
              <select
                value={diffTo}
                onChange={(e) => setDiffTo(e.target.value)}
                className="w-full px-3 py-2 rounded-xl bg-[#070b15] border border-white/[0.08] text-xs font-mono text-slate-200 outline-none"
              >
                {versions.map((v) => (
                  <option key={v.version_id} value={v.version_id}>
                    v{v.version_number} ({v.content_sha256.slice(0, 8)})
                  </option>
                ))}
              </select>
            </div>
            <button
              type="button"
              disabled={diffLoading || !diffFrom || !diffTo}
              onClick={() => void handleRunDiff()}
              className="px-4 py-2 rounded-xl bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-400/40 text-xs font-mono font-semibold text-cyan-100"
            >
              {diffLoading ? 'DIFFING...' : 'Compute Structural Diff'}
            </button>
          </div>

          {diffError && (
            <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/25 text-xs font-mono text-rose-300">
              {diffError}
            </div>
          )}

          {diffResult && (
            <div className="space-y-4">
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 font-mono tabular-nums">
                <div className="p-3 rounded-xl bg-emerald-500/10 border border-emerald-500/25">
                  <div className="text-[10px] uppercase text-emerald-300">Added Records</div>
                  <div className="text-2xl font-semibold text-emerald-200 mt-1">
                    +{diffResult.added_ids.length}
                  </div>
                </div>
                <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/25">
                  <div className="text-[10px] uppercase text-rose-300">Removed Records</div>
                  <div className="text-2xl font-semibold text-rose-200 mt-1">
                    -{diffResult.removed_ids.length}
                  </div>
                </div>
                <div className="p-3 rounded-xl bg-amber-500/10 border border-amber-500/25">
                  <div className="text-[10px] uppercase text-amber-300">Modified Sequences</div>
                  <div className="text-2xl font-semibold text-amber-200 mt-1">
                    ~{diffResult.modified_ids.length}
                  </div>
                </div>
                <div className="p-3 rounded-xl bg-[#070b15] border border-white/[0.08]">
                  <div className="text-[10px] uppercase text-slate-400">Unchanged</div>
                  <div className="text-2xl font-semibold text-slate-100 mt-1">
                    {diffResult.unchanged_count}
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-3 gap-3">
                <div className="p-3 rounded-xl bg-[#070b15] border border-white/[0.06] space-y-1.5">
                  <div className="text-[10px] font-mono uppercase text-emerald-300">Added IDs</div>
                  {diffResult.added_ids.length === 0 ? (
                    <div className="text-xs font-mono text-slate-500">None</div>
                  ) : (
                    diffResult.added_ids.map((id) => (
                      <div key={id} className="text-[11px] font-mono text-emerald-200 truncate">
                        + {id}
                      </div>
                    ))
                  )}
                </div>

                <div className="p-3 rounded-xl bg-[#070b15] border border-white/[0.06] space-y-1.5">
                  <div className="text-[10px] font-mono uppercase text-rose-300">Removed IDs</div>
                  {diffResult.removed_ids.length === 0 ? (
                    <div className="text-xs font-mono text-slate-500">None</div>
                  ) : (
                    diffResult.removed_ids.map((id) => (
                      <div key={id} className="text-[11px] font-mono text-rose-200 truncate">
                        - {id}
                      </div>
                    ))
                  )}
                </div>

                <div className="p-3 rounded-xl bg-[#070b15] border border-white/[0.06] space-y-1.5">
                  <div className="text-[10px] font-mono uppercase text-amber-300">Modified Sequences</div>
                  {diffResult.modified_ids.length === 0 ? (
                    <div className="text-xs font-mono text-slate-500">None</div>
                  ) : (
                    diffResult.modified_ids.map((item, idx) => {
                      if (typeof item === 'string') {
                        return (
                          <div key={idx} className="text-[11px] font-mono text-amber-200 truncate">
                            ~ {item}
                          </div>
                        );
                      }
                      return (
                        <div key={item.record_id} className="text-[11px] font-mono text-amber-200">
                          ~ {item.record_id}{' '}
                          <span className="text-slate-400">
                            ({item.old_length} → {item.new_length}, Δ{item.length_delta})
                          </span>
                        </div>
                      );
                    })
                  )}
                </div>
              </div>

              {/* Metric Deltas */}
              <div className="p-3 rounded-xl bg-[#070b15] border border-white/[0.06]">
                <div className="text-[10px] font-mono uppercase text-slate-400 mb-2">
                  Descriptive Metric Deltas
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11px] font-mono tabular-nums">
                  {Object.entries(diffResult.metric_deltas || {})
                    .filter(([, v]) => v !== null && v !== undefined)
                    .map(([k, v]) => {
                      const num =
                        typeof v === 'number' ? v : typeof v === 'object' && v ? v.delta ?? 0 : 0;
                      return (
                        <div
                          key={k}
                          className="flex items-center justify-between px-2.5 py-1.5 rounded-lg bg-[#0c101b] border border-white/[0.05]"
                        >
                          <span className="text-slate-400 truncate mr-2">{k}</span>
                          <span
                            className={
                              num > 0
                                ? 'text-emerald-300'
                                : num < 0
                                ? 'text-rose-300'
                                : 'text-slate-400'
                            }
                          >
                            {num > 0 ? `+${num}` : String(num)}
                          </span>
                        </div>
                      );
                    })}
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* SUB-TAB 4: RO-CRATE 1.1 JSON-LD MANIFEST */}
      {subTab === 'rocrate' && (
        <div className="surface-panel rounded-2xl p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                W3C PROV-O / RO-Crate 1.1 JSON-LD Provenance Manifest
              </h2>
              <p className="text-[11px] font-mono text-slate-400">
                Dataset: {activeDataset?.name || 'None'} • Version: {selectedVersionId || 'None'}
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={!rocrateJson}
                onClick={() => {
                  if (!rocrateJson) return;
                  void navigator.clipboard.writeText(JSON.stringify(rocrateJson, null, 2));
                  setCopiedCrate(true);
                  setTimeout(() => setCopiedCrate(false), 1800);
                }}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-white/[0.05] hover:bg-white/[0.1] border border-white/[0.1] text-xs font-mono text-slate-200"
              >
                <Copy className="w-3.5 h-3.5" />
                {copiedCrate ? 'Copied!' : 'Copy JSON-LD'}
              </button>
              <button
                type="button"
                disabled={!rocrateJson}
                onClick={handleDownloadRoCrate}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-400/40 text-xs font-mono text-cyan-100"
              >
                <Download className="w-3.5 h-3.5" />
                Download .jsonld
              </button>
            </div>
          </div>

          {loadingRocrate ? (
            <div className="py-12 text-center text-xs font-mono text-cyan-400 animate-pulse">
              GENERATING RO-CRATE 1.1 JSON-LD GRAPH...
            </div>
          ) : rocrateJson ? (
            <pre className="p-4 rounded-xl bg-[#070b15] border border-white/[0.06] overflow-x-auto max-h-[520px] text-[11px] font-mono text-cyan-100/90 leading-relaxed">
              {JSON.stringify(rocrateJson, null, 2)}
            </pre>
          ) : (
            <div className="py-12 text-center text-xs font-mono text-slate-500">
              Select a dataset version in Catalog &amp; Analytics to inspect its RO-Crate 1.1 manifest.
            </div>
          )}
        </div>
      )}
    </div>
  );
};
