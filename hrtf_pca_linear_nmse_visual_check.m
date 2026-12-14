%% HRTF | LINEAR-NMSE PCA ORACLE VISUAL CHECK (Step 2)
% Read-only evaluation of PCA bases created by hrtf_pca_linear_nmse_basis.m.
% No fitting, no encoder, no leakage into the saved PCA basis.
% Ground truth: SOFA -> FFT -> SH L=16 -> max(abs(Y64*C),dbFloor).
% PCA oracle coefficients are projected from the FULL original HRTF.
% PRIMARY metric: per-subject NMSE in LINEAR MAGNITUDE.
% Displays spectra/maps in dB for interpretability, with dB RMSE secondary.
% Negative PCA amplitudes are left unchanged for NMSE and clipped ONLY
% when converting to dB for the plots / secondary RMSE.

%% SETTINGS
clear; clc;
cfg.rootDir = '/Users/one/Study/HRTF modeling /Matlab and datasets/hrtf-vmf-modeling';
cfg.dataDir = fullfile(fileparts(cfg.rootDir),'HUTUBS','HRIRs');
cfg.ear = 1;                 % 1 or 2
cfg.fold = 1;                % 1..6
cfg.ranks = 64;              % 32, 64, or [32 64] (must be built first)
cfg.subjectSet = 'test';     % 'test', 'val', 'train'
cfg.subjectIDs = 72;         % actual HUTUBS pp IDs, e.g. 72; [] = auto-select
cfg.nSubjectsSpread = 1;    % limit figures (1 subject => 2 figures)
cfg.mapHz = [1000 6000 12000];
cfg.directionsDeg = [0 0; 90 0; -90 0];
cfg.spectrumViewHz = [200 18000];
cfg.showSpectra = true;
cfg.showSpatial = true;
cfg.saveFigures = false;
cfg.errorMapLimitDb = 15;

%% LOAD THE NEW LINEAR PCA BASIS
assert(ismember(cfg.ear,1:2) && ismember(cfg.fold,1:6));
assert(~isempty(cfg.ranks) && all(ismember(cfg.ranks,[32 64])));
assert(cfg.nSubjectsSpread>=1 && cfg.errorMapLimitDb>0);
assert(size(cfg.directionsDeg,2)==2 && ~isempty(cfg.directionsDeg));
assert(exist('SOFAload','file')~=0 && exist('real_sh_matrix','file')~=0, ...
    'SOFAload and real_sh_matrix must be on MATLAB path.');
assert(isfolder(cfg.dataDir),'SOFA directory not found: %s',cfg.dataDir);
cfg.ranks=unique(cfg.ranks,'stable');
nRanks=numel(cfg.ranks);
P=cell(1,nRanks);
for r=1:nRanks
    file=fullfile(cfg.rootDir,'results', ...
        sprintf('magnitude_linear_nmse_pca_basis_R%d',cfg.ranks(r)), ...
        sprintf('fold_%d_ear_%d.mat',cfg.fold,cfg.ear));
    assert(isfile(file),'Missing LINEAR-NMSE PCA basis: %s',file);
    P{r}=load(file,'basis','meanVec','meta');
    m=P{r}.meta;
    assert(strcmp(m.targetMode,'magnitude_linear_nmse'), ...
        'This visual checker requires the NEW LINEAR-NMSE basis.');
    assert(m.fold==cfg.fold && m.ear==cfg.ear && m.latentDim==cfg.ranks(r), ...
        'PCA metadata fold/ear/rank mismatch.');
    assert(m.nDirs==64 && m.Nfft==4096 && m.L==16 && m.nFreq==2049, ...
        'Unexpected magnitude target dimensions.');
    assert(isequal(size(P{r}.basis),[m.nDirs*m.nFreq cfg.ranks(r)]) && ...
        numel(P{r}.meanVec)==m.nDirs*m.nFreq, ...
        'Unexpected PCA basis/mean dimensions.');
    if r>1
        m0=P{1}.meta;
        assert(isequal(m.trainIDs(:),m0.trainIDs(:)) && ...
               isequal(m.valIDs(:),m0.valIDs(:)) && ...
               isequal(m.testIDs(:),m0.testIDs(:)) && ...
               isequal(m.subjectIDs(:),m0.subjectIDs(:)) && ...
               abs(double(m.dbFloor)-double(m0.dbFloor))<1e-12 && ...
               max(abs(double(m.dirs64(:))-double(m0.dirs64(:))))<1e-10 && ...
               max(abs(double(m.freqHz(:))-double(m0.freqHz(:))))<1e-8, ...
            'PCA ranks use different subject splits or target grids.');
    end
end
m=P{1}.meta;
nDirs=double(m.nDirs); nFreq=double(m.nFreq);
freqHz=double(m.freqHz(:)); dirs64=double(m.dirs64);
assert(isequal(size(dirs64),[nDirs 3]) && ...
    max(abs(vecnorm(dirs64,2,2)-1))<1e-3,'Invalid direction grid.');
[az64,el64,~]=cart2sph(dirs64(:,1),dirs64(:,2),dirs64(:,3));
Y64=real_sh_matrix(m.L,az64,el64);
assert(isequal(size(Y64),[nDirs,(m.L+1)^2]),'Wrong SH interpolation.');
assert(all(cfg.mapHz>=0 & cfg.mapHz<=freqHz(end)) && ...
    cfg.spectrumViewHz(1)>=0 && cfg.spectrumViewHz(2)<=freqHz(end) && ...
    cfg.spectrumViewHz(1)<cfg.spectrumViewHz(2), ...
    'Plot frequency outside FFT range.');

% Use the saved split. Never create a new split here.
switch lower(cfg.subjectSet)
    case 'test', poolIDs=double(m.testIDs(:));
    case 'val', poolIDs=double(m.valIDs(:));
    case 'train', poolIDs=double(m.trainIDs(:));
    otherwise, error('subjectSet must be test, val, or train.');
end
if isempty(cfg.subjectIDs)
    nSel=min(cfg.nSubjectsSpread,numel(poolIDs));
    ix=unique(round(linspace(1,numel(poolIDs),nSel)),'stable');
    selectedIDs=poolIDs(ix);
else
    selectedIDs=double(cfg.subjectIDs(:));
    assert(all(ismember(selectedIDs,poolIDs)), ...
        'One or more selected subject IDs are not in the saved %s split.',cfg.subjectSet);
end
assert(numel(unique(selectedIDs))==numel(selectedIDs),'Repeated subject IDs.');

mapIdx=zeros(1,numel(cfg.mapHz));
for j=1:numel(cfg.mapHz)
    [~,mapIdx(j)]=min(abs(freqHz-cfg.mapHz(j)));
end
assert(numel(unique(mapIdx))==numel(mapIdx),'Duplicate FFT bins for mapHz.');
nViewDirs=size(cfg.directionsDeg,1);
dirIdx=zeros(1,nViewDirs);
for j=1:nViewDirs
    az=deg2rad(cfg.directionsDeg(j,1));
    el=deg2rad(cfg.directionsDeg(j,2));
    v=[cos(el)*cos(az);cos(el)*sin(az);sin(el)];
    [~,dirIdx(j)]=max(dirs64*v);
end
azDeg=rad2deg(az64(:)); elDeg=rad2deg(el64(:));
fprintf('LINEAR PCA VISUAL | ear=%d fold=%d split=%s ranks=%s\n', ...
    cfg.ear,cfg.fold,cfg.subjectSet,mat2str(cfg.ranks));
fprintf('Subjects: %s\n',mat2str(selectedIDs(:).'));

%% ORACLE PROJECTION AND COMPARISON
for subj=1:numel(selectedIDs)
    sid=selectedIDs(subj);
    sofaPath=fullfile(cfg.dataDir,sprintf('pp%d_HRIRs_measured.sofa',sid));
    if ~isfile(sofaPath)
        sofaPath=fullfile(cfg.dataDir,sprintf('pp%03d_HRIRs_measured.sofa',sid));
    end
    assert(isfile(sofaPath),'Missing SOFA subject pp%d.',sid);
    sofa=SOFAload(sofaPath);
    assert(abs(double(sofa.Data.SamplingRate)-double(m.fs))<1e-3, ...
        'Sampling rate does not match PCA.');
    pos=double(sofa.SourcePosition(:,1:2));
    Ym=real_sh_matrix(m.L,deg2rad(pos(:,1)),deg2rad(pos(:,2)));
    h=squeeze(sofa.Data.IR(:,cfg.ear,:));
    assert(size(h,1)==size(Ym,1),'SOFA measurement directions mismatch.');
    H=fft(double(h),m.Nfft,2);
    C=Ym\H(:,1:nFreq);
    gt=single(max(abs(Y64*C),double(m.dbFloor))); % LINEAR, matches Step 2
    assert(isequal(size(gt),[nDirs nFreq]) && all(isfinite(gt(:))), ...
        'Invalid linear ground truth.');
    clear sofa pos Ym h H C

    gtVec=double(gt(:));
    gtDb=toDb(double(gt),m.dbFloor);
    energy=sum(gtVec.^2);
    rec=cell(1,nRanks); recDb=cell(1,nRanks); errorDb=cell(1,nRanks);
    nmse=zeros(1,nRanks); baseNmse=zeros(1,nRanks);
    rmseDb=zeros(1,nRanks); mapNmse=zeros(nRanks,numel(mapIdx));
    mapRmseDb=zeros(nRanks,numel(mapIdx)); negativeFrac=zeros(1,nRanks);
    for r=1:nRanks
        Br=double(P{r}.basis);
        mu=double(P{r}.meanVec);
        z=Br.'*(gtVec-mu);                   % ORACLE from full original
        rec{r}=reshape(mu+Br*z,nDirs,nFreq); % signed LINEAR PCA prediction
        nmse(r)=sum((rec{r}(:)-gtVec).^2)/energy;
        baseNmse(r)=sum((mu-gtVec).^2)/energy;
        negativeFrac(r)=nnz(rec{r}<0)/numel(gt);
        recDb{r}=toDb(rec{r},m.dbFloor);     % clip ONLY for dB display
        errorDb{r}=recDb{r}-gtDb;
        rmseDb(r)=sqrt(mean(errorDb{r}(:).^2));
        for j=1:numel(mapIdx)
            k=mapIdx(j);
            mapNmse(r,j)=sum((rec{r}(:,k)-double(gt(:,k))).^2)/ ...
                max(sum(double(gt(:,k)).^2),eps);
            mapRmseDb(r,j)=sqrt(mean(errorDb{r}(:,k).^2));
        end
    end
    fprintf('\nSubject pp%d | %s | FULL BAND\n',sid,cfg.subjectSet);
    for r=1:nRanks
        fprintf(['  R=%d | NMSE oracle=%.6f, baseline=%.6f | dB RMSE=%.3f', ...
                 ' | negative amplitudes=%.2f%%\n'],cfg.ranks(r), ...
            nmse(r),baseNmse(r),rmseDb(r),100*negativeFrac(r));
        fprintf('       spatial-frequency NMSE: %s\n',mat2str(mapNmse(r,:),4));
    end

    %% SPECTRA: dB for inspection, original and oracle
    if cfg.showSpectra
        fig=figure('Color','w','Name',sprintf('Linear-NMSE PCA spectra | pp%d',sid), ...
            'Position',[80 80 1450 670]);
        lay=tiledlayout(2,nViewDirs,'TileSpacing','compact','Padding','compact');
        cols=lines(nRanks);
        legendNames=[{'Original'},arrayfun(@(x)sprintf('PCA R=%d',x), ...
            cfg.ranks,'UniformOutput',false)];
        for j=1:nViewDirs
            d=dirIdx(j);
            ax=nexttile(lay,j);
            plot(ax,freqHz,gtDb(d,:),'k-','LineWidth',1.5); hold(ax,'on');
            for r=1:nRanks
                plot(ax,freqHz,recDb{r}(d,:),'-','LineWidth',1.0, ...
                    'Color',cols(r,:));
            end
            hold(ax,'off'); grid(ax,'on'); xlim(ax,cfg.spectrumViewHz);
            title(ax,sprintf('az %.1f, el %.1f deg',azDeg(d),elDeg(d)));
            xlabel(ax,'Frequency (Hz)'); ylabel(ax,'Magnitude (dB)');
            if j==1, legend(ax,legendNames,'Location','best'); end
            ax=nexttile(lay,nViewDirs+j); hold(ax,'on');
            for r=1:nRanks
                plot(ax,freqHz,abs(errorDb{r}(d,:)), ...
                    'Color',cols(r,:),'LineWidth',1.0);
            end
            hold(ax,'off'); grid(ax,'on'); xlim(ax,cfg.spectrumViewHz);
            title(ax,'Absolute dB error');
            xlabel(ax,'Frequency (Hz)'); ylabel(ax,'|Error| (dB)');
        end
        title(lay,sprintf('LINEAR-NMSE PCA ORACLE | pp%d ear%d fold%d | NMSE R%d = %.4f', ...
            sid,cfg.ear,cfg.fold,cfg.ranks(1),nmse(1)));
        if cfg.saveFigures
            out=fullfile(cfg.rootDir,'results',sprintf( ...
                'linear_nmse_pca_spectra_pp%d_ear%d_fold%d.png',sid,cfg.ear,cfg.fold));
            exportgraphics(fig,out,'Resolution',150);
        end
    end

    %% SPATIAL MAPS: original, oracle, and dB error at selected bins
    if cfg.showSpatial
        nCols=numel(mapIdx); nRows=1+2*nRanks;
        fig=figure('Color','w','Name',sprintf('Linear-NMSE PCA maps | pp%d',sid), ...
            'Position',[80 80 1500 950]);
        lay=tiledlayout(nRows,nCols,'TileSpacing','compact','Padding','compact');
        for j=1:nCols
            k=mapIdx(j);
            vals=gtDb(:,k);
            for r=1:nRanks
                vals=[vals;recDb{r}(:,k)]; %#ok<AGROW>
            end
            lims=[min(vals)-1, max(vals)+1];
            if lims(2)<=lims(1),lims=lims+[-1 1];end
            ax=nexttile(lay,j);
            plotMap(ax,azDeg,elDeg,gtDb(:,k),lims, ...
                sprintf('Original | %.0f Hz',freqHz(k)),false);
            for r=1:nRanks
                ax=nexttile(lay,(2*r-1)*nCols+j);
                plotMap(ax,azDeg,elDeg,recDb{r}(:,k),lims, ...
                    sprintf('PCA R=%d | %.0f Hz',cfg.ranks(r),freqHz(k)),false);
                ax=nexttile(lay,2*r*nCols+j);
                plotMap(ax,azDeg,elDeg,abs(errorDb{r}(:,k)), ...
                    [0 cfg.errorMapLimitDb], ...
                    sprintf('Error R=%d | NMSE %.3f | %.2f dB', ...
                        cfg.ranks(r),mapNmse(r,j),mapRmseDb(r,j)),true);
            end
        end
        title(lay,sprintf('LINEAR-NMSE PCA SPATIAL MAPS | pp%d ear%d fold%d', ...
            sid,cfg.ear,cfg.fold));
        if cfg.saveFigures
            out=fullfile(cfg.rootDir,'results',sprintf( ...
                'linear_nmse_pca_maps_pp%d_ear%d_fold%d.png',sid,cfg.ear,cfg.fold));
            exportgraphics(fig,out,'Resolution',150);
        end
    end
end
fprintf('\nDONE. PCA oracle only; bases unchanged.\n');

%% LOCAL FUNCTIONS
function v=toDb(A,dbFloor)
    v=20*log10(max(double(A),double(dbFloor)));
end

function plotMap(ax,azDeg,elDeg,vals,lims,label,isError)
    scatter(ax,azDeg,elDeg,62,vals,'filled');
    xlim(ax,[-185 185]); ylim(ax,[-95 95]); caxis(ax,lims);
    if isError
        colormap(ax,hot(256));
    else
        colormap(ax,parula(256));
    end
    grid(ax,'on'); title(ax,label,'FontSize',10);
    xlabel(ax,'Azimuth (deg)'); ylabel(ax,'Elevation (deg)'); colorbar(ax);
end
