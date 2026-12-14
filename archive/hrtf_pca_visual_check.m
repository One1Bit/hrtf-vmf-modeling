%% HRTF MAGNITUDE PCA | VISUAL ORACLE CHECK ON HELD-OUT SUBJECTS
% Uses existing magnitude_db PCA bases; never trains or changes a model.
% Ground truth matches the PCA target pipeline exactly:
% SOFA HRIR -> FFT -> complex SH (L=16) -> |Y64*C| -> magnitude dB.
% IMPORTANT: PCA "oracle" obtains z from the FULL ground-truth HRTF.
% This is a test of the fixed PCA basis, NOT sparse-vMF prediction.
% Figures: (1) spectra and errors at selected directions;
%          (2) spherical sampling maps at selected frequencies.
% Only edit SETTINGS. No new folders/files unless saveFigures=true.

%% 0 | SETTINGS
clear; clc;
cfg.rootDir = '/Users/one/Study/HRTF modeling /Matlab and datasets/hrtf-vmf-modeling';
cfg.dataDir = fullfile(fileparts(cfg.rootDir),'HUTUBS','HRIRs');
cfg.ear = 1;                  % 1 or 2
cfg.fold = 1;                 % 1..6
cfg.ranks = [32 64];          % [32], [64], or [32 64]

% Select SUBJECTS by actual HUTUBS ID, e.g. [1 14 25]; leave [] to pick
% cfg.nSubjectsSpread from the held-out subjects in the chosen fold.
cfg.subjectSet = 'test';      % 'test', 'val', or 'train'
cfg.subjectIDs = [];          % actual SOFA pp<ID>, NOT dataset indices
cfg.nSubjectsSpread = 3;

% Frequencies used for spatial comparison (nearest FFT bins used).
cfg.mapHz = [1000 6000 12000];
% Spectra: nearest available direction on the 64-point Fibonacci grid.
% Rows = [azimuth_deg elevation_deg]. Actual chosen angles are printed.
cfg.directionsDeg = [0 0; 90 0; -90 0];
cfg.spectrumViewHz = [200 18000];  % display only; full-band metrics unchanged

cfg.showSpectra = true;
cfg.showSpatial = true;
cfg.saveFigures = false;      % true saves PNGs in existing results folder
cfg.errorMapLimitDb = 15;    % absolute-error color scale: 0 to this value

%% 1 | LOAD EXISTING BASES AND CHECK METADATA
assert(ismember(cfg.ear,[1 2]) && ismember(cfg.fold,1:6));
assert(~isempty(cfg.ranks) && all(ismember(cfg.ranks,[32 64])));
assert(all(isfinite(cfg.mapHz)) && all(cfg.mapHz>=0));
assert(size(cfg.directionsDeg,2)==2 && ~isempty(cfg.directionsDeg));
assert(cfg.nSubjectsSpread>=1 && cfg.errorMapLimitDb>0);
assert(exist('SOFAload','file')~=0 && exist('real_sh_matrix','file')~=0, ...
    'SOFAload and real_sh_matrix must be on the MATLAB path.');
assert(isfolder(cfg.dataDir),'SOFA directory not found: %s',cfg.dataDir);
cfg.ranks = unique(cfg.ranks,'stable');
nRanks = numel(cfg.ranks);
P = cell(1,nRanks);
for r = 1:nRanks
    rankR = cfg.ranks(r);
    f = fullfile(cfg.rootDir,'results', ...
        sprintf('magnitude_db_pca_basis_R%d',rankR), ...
        sprintf('fold_%d_ear_%d.mat',cfg.fold,cfg.ear));
    assert(isfile(f),'Missing saved magnitude PCA basis: %s',f);
    P{r} = load(f,'basis','meanVec','meta');
    m = P{r}.meta;
    assert(isfield(m,'targetMode') && strcmp(m.targetMode,'magnitude_db'), ...
        'Expected magnitude_db basis, not complex SH.');
    assert(m.fold==cfg.fold && m.ear==cfg.ear && m.latentDim==rankR, ...
        'PCA file fold/ear/rank does not match SETTINGS.');
    assert(isequal(size(P{r}.basis),[m.nDirs*m.nFreq,rankR]) && ...
        numel(P{r}.meanVec)==m.nDirs*m.nFreq, ...
        'Unexpected PCA basis/mean dimensions.');
    assert(m.nDirs==64 && m.L==16 && m.Nfft==4096, ...
        'Unexpected PCA target geometry.');
    if r>1
        m0 = P{1}.meta;
        assert(isequal(m.testIDs(:),m0.testIDs(:)) && ...
            isequal(m.trainIDs(:),m0.trainIDs(:)) && ...
            isequal(m.valIDs(:),m0.valIDs(:)) && ...
            isequal(m.subjectIDs(:),m0.subjectIDs(:)) && ...
            abs(m.dbFloor-m0.dbFloor)<1e-12 && ...
            max(abs(double(m.dirs64(:))-double(m0.dirs64(:))))<1e-10 && ...
            max(abs(double(m.freqHz(:))-double(m0.freqHz(:))))<1e-8, ...
            'R=32 and R=64 were not built with identical target settings.');
    end
end
m = P{1}.meta;
nDirs = double(m.nDirs);
nFreq = double(m.nFreq);
freqHz = double(m.freqHz(:));
dirs64 = double(m.dirs64);
assert(isequal(size(dirs64),[nDirs 3]) && ...
    max(abs(vecnorm(dirs64,2,2)-1))<1e-3, ...
    'Invalid PCA direction vectors.');
[az64,el64,~] = cart2sph(dirs64(:,1),dirs64(:,2),dirs64(:,3));
Y64 = real_sh_matrix(m.L,az64,el64);
assert(isequal(size(Y64),[nDirs,(m.L+1)^2]), ...
    'SH matrix does not match PCA target.');
assert(all(cfg.mapHz<=freqHz(end)) && ...
    cfg.spectrumViewHz(1)>=0 && cfg.spectrumViewHz(2)<=freqHz(end) && ...
    cfg.spectrumViewHz(1)<cfg.spectrumViewHz(2), ...
    'Requested plot frequencies exceed the saved FFT grid.');

% Determine held-out/train/validation subjects from PCA metadata, not a
% fresh random split. User-specified IDs must belong to the chosen set.
switch lower(cfg.subjectSet)
    case 'test',  poolIDs = double(m.testIDs(:));
    case 'val',   poolIDs = double(m.valIDs(:));
    case 'train', poolIDs = double(m.trainIDs(:));
    otherwise, error('subjectSet must be test, val, or train.');
end
if isempty(cfg.subjectIDs)
    count = min(cfg.nSubjectsSpread,numel(poolIDs));
    idx = unique(round(linspace(1,numel(poolIDs),count)),'stable');
    selectedIDs = poolIDs(idx);
else
    selectedIDs = cfg.subjectIDs(:);
    assert(all(ismember(selectedIDs,poolIDs)), ...
        'One or more subjectIDs are NOT in the chosen PCA %s split.',cfg.subjectSet);
end
assert(numel(unique(selectedIDs))==numel(selectedIDs), ...
    'Duplicate subject IDs in SETTINGS.');

mapIdx = zeros(1,numel(cfg.mapHz));
for q=1:numel(cfg.mapHz)
    [~,mapIdx(q)] = min(abs(freqHz-cfg.mapHz(q)));
end
assert(numel(unique(mapIdx))==numel(mapIdx), ...
    'Two requested map frequencies resolve to the same FFT bin.');

nViewDirs = size(cfg.directionsDeg,1);
dirIdx = zeros(1,nViewDirs);
for q=1:nViewDirs
    az = deg2rad(cfg.directionsDeg(q,1));
    el = deg2rad(cfg.directionsDeg(q,2));
    v = [cos(el)*cos(az);cos(el)*sin(az);sin(el)];
    [~,dirIdx(q)] = max(dirs64*v);
end
azDeg = rad2deg(az64(:));
elDeg = rad2deg(el64(:));
fprintf('PCA VISUAL CHECK | ear=%d, fold=%d, split=%s, ranks=%s\n', ...
    cfg.ear,cfg.fold,cfg.subjectSet,mat2str(cfg.ranks));
fprintf('  SOFA IDs: %s\n',mat2str(selectedIDs(:).'));
fprintf('  Map frequency targets [Hz]: %s\n',mat2str(cfg.mapHz));
fprintf('  Actual FFT bin Hz: %s\n',mat2str(round(freqHz(mapIdx),1).'));
for q=1:nViewDirs
    fprintf('  Spectrum direction: requested [%.1f %.1f], actual [%.1f %.1f] deg\n', ...
        cfg.directionsDeg(q,:),azDeg(dirIdx(q)),elDeg(dirIdx(q)));
end

%% 2 | LOAD ONLY SELECTED ORIGINAL SUBJECTS, PROJECT, COMPARE
for subj = 1:numel(selectedIDs)
    subjectID = selectedIDs(subj);
    sofaPath = fullfile(cfg.dataDir,sprintf('pp%d_HRIRs_measured.sofa',subjectID));
    if ~isfile(sofaPath)
        sofaPath = fullfile(cfg.dataDir,sprintf('pp%03d_HRIRs_measured.sofa',subjectID));
    end
    assert(isfile(sofaPath),'SOFA file not found for subject %d.',subjectID);
    sofa = SOFAload(sofaPath);
    assert(abs(double(sofa.Data.SamplingRate)-double(m.fs))<1e-3, ...
        'SOFA sampling rate does not match PCA basis.');
    pos = double(sofa.SourcePosition(:,1:2));
    Ymeasured = real_sh_matrix(m.L,deg2rad(pos(:,1)),deg2rad(pos(:,2)));
    h = squeeze(sofa.Data.IR(:,cfg.ear,:));
    assert(size(h,1)==size(Ymeasured,1),'Wrong SOFA direction count.');
    H = fft(double(h),m.Nfft,2);
    C = Ymeasured \ H(:,1:nFreq);
    gt = single(20*log10(max(abs(Y64*C),double(m.dbFloor))));
    assert(isequal(size(gt),[nDirs nFreq]) && all(isfinite(gt(:))), ...
        'Invalid ground truth magnitude dB target.');
    clear sofa H C h Ymeasured

    rec = cell(1,nRanks);
    errDb = cell(1,nRanks);
    baseline = zeros(1,nRanks);
    rmseFull = zeros(1,nRanks);
    rmseMap = zeros(nRanks,numel(mapIdx));
    for r=1:nRanks
        mu = P{r}.meanVec;
        Br = P{r}.basis;
        gtVec = gt(:);
        z = Br.'*(gtVec-mu);  % Oracle: uses full target HRTF!
        rec{r} = reshape(mu+Br*z,nDirs,nFreq);
        errDb{r} = double(rec{r})-double(gt);
        rmseFull(r) = sqrt(mean(errDb{r}(:).^2));
        diffFocus = errDb{r}(:,mapIdx);
        rmseMap(r,:) = sqrt(mean(diffFocus.^2,1));
        baseDiff = double(mu)-double(gtVec);
        baseline(r) = sqrt(mean(baseDiff.^2));
    end

    fprintf('\nSUBJECT pp%d | %s\n',subjectID,cfg.subjectSet);
    for r=1:nRanks
        fprintf('  R=%d: FULL %.3f dB | mean baseline %.3f dB | map-frequency RMSE %s dB\n', ...
            cfg.ranks(r),rmseFull(r),baseline(r),mat2str(round(rmseMap(r,:),2)));
    end

    %% 3 | SPECTRA: SAME DIRECTIONS, ORIGINAL VS EACH PCA RANK
    if cfg.showSpectra
        figSpec = figure('Color','w','Name',sprintf('PCA spectra | pp%d | ear%d', ...
            subjectID,cfg.ear),'Position',[80 80 1450 680]);
        lay=tiledlayout(2,nViewDirs,'TileSpacing','compact','Padding','compact');
        cols=lines(nRanks);
        legendNames = [{'Original'},arrayfun(@(x)sprintf('PCA R=%d',x), ...
            cfg.ranks,'UniformOutput',false)];
        for q=1:nViewDirs
            d=dirIdx(q);
            ax=nexttile(lay,q);
            plot(ax,freqHz,double(gt(d,:)),'k-','LineWidth',1.5); hold(ax,'on');
            for r=1:nRanks
                plot(ax,freqHz,double(rec{r}(d,:)),'-','LineWidth',1.0, ...
                    'Color',cols(r,:));
            end
            hold(ax,'off'); grid(ax,'on');
            xlim(ax,cfg.spectrumViewHz);
            title(ax,sprintf('pp%d | az %.1f, el %.1f deg',subjectID, ...
                azDeg(d),elDeg(d)));
            xlabel(ax,'Frequency (Hz)'); ylabel(ax,'Magnitude (dB)');
            if q==1, legend(ax,legendNames,'Location','best'); end

            ax=nexttile(lay,nViewDirs+q);
            hold(ax,'on');
            for r=1:nRanks
                plot(ax,freqHz,abs(errDb{r}(d,:)),'LineWidth',1.0, ...
                    'Color',cols(r,:));
            end
            hold(ax,'off'); grid(ax,'on');
            xlim(ax,cfg.spectrumViewHz);
            title(ax,'Absolute reconstruction error');
            xlabel(ax,'Frequency (Hz)'); ylabel(ax,'|Error| (dB)');
        end
        title(lay,sprintf('ORIGINAL vs PCA ORACLE | pp%d, ear %d, fold %d', ...
            subjectID,cfg.ear,cfg.fold));
        if cfg.saveFigures
            filename=fullfile(cfg.rootDir,'results', ...
                sprintf('pca_spectra_pp%d_ear%d_fold%d.png',subjectID,cfg.ear,cfg.fold));
            exportgraphics(figSpec,filename,'Resolution',160);
        end
    end

    %% 4 | SPATIAL DISTRIBUTION: ORIGINAL, RECON, ABSOLUTE ERROR
    if cfg.showSpatial
        nRows=1+2*nRanks;
        nCols=numel(mapIdx);
        figMap=figure('Color','w','Name',sprintf('PCA spatial | pp%d | ear%d', ...
            subjectID,cfg.ear),'Position',[80 80 1550 960]);
        lay=tiledlayout(nRows,nCols,'TileSpacing','compact','Padding','compact');
        for q=1:nCols
            f=mapIdx(q);
            vals=double(gt(:,f));
            for r=1:nRanks
                vals=[vals;double(rec{r}(:,f))]; %#ok<AGROW>
            end
            magLimits=[min(vals)-1, max(vals)+1]; % same color scale within a frequency
            if magLimits(2)<=magLimits(1), magLimits=magLimits+[-1 1]; end
            ax=nexttile(lay,q);
            plotDirectionMap(ax,azDeg,elDeg,double(gt(:,f)),magLimits, ...
                sprintf('Original | %.0f Hz',freqHz(f)),false);
            for r=1:nRanks
                rowRecon=2*r;
                rowError=2*r+1;
                ax=nexttile(lay,(rowRecon-1)*nCols+q);
                plotDirectionMap(ax,azDeg,elDeg,double(rec{r}(:,f)),magLimits, ...
                    sprintf('PCA R=%d | %.0f Hz',cfg.ranks(r),freqHz(f)),false);
                ax=nexttile(lay,(rowError-1)*nCols+q);
                plotDirectionMap(ax,azDeg,elDeg,abs(errDb{r}(:,f)), ...
                    [0 cfg.errorMapLimitDb], ...
                    sprintf('|Error| R=%d | %.2f dB RMSE', ...
                    cfg.ranks(r),rmseMap(r,q)),true);
            end
        end
        title(lay,sprintf('SPATIAL MAPS | pp%d, ear %d, fold %d | 64 sampled directions', ...
            subjectID,cfg.ear,cfg.fold));
        if cfg.saveFigures
            filename=fullfile(cfg.rootDir,'results', ...
                sprintf('pca_maps_pp%d_ear%d_fold%d.png',subjectID,cfg.ear,cfg.fold));
            exportgraphics(figMap,filename,'Resolution',160);
        end
    end
end
fprintf('\nDONE. Plotted PCA ORACLE on selected %s subjects; no model training.\n', ...
    cfg.subjectSet);

%% LOCAL FUNCTIONS
function plotDirectionMap(ax,azDeg,elDeg,values,lims,label,isError)
    scatter(ax,azDeg,elDeg,62,values,'filled');
    xlim(ax,[-185 185]); ylim(ax,[-95 95]);
    caxis(ax,lims);
    if isError
        colormap(ax,hot(256));
    else
        colormap(ax,parula(256));
    end
    grid(ax,'on');
    title(ax,label,'FontSize',10);
    xlabel(ax,'Azimuth (deg)'); ylabel(ax,'Elevation (deg)');
    colorbar(ax);
end
