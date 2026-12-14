%% HRTF ENCODER | VISUAL CHECK AGAINST PCA ORACLE AND ORIGINAL
% No training, no PCA fitting. Uses the SAVED fixed-shared vMF encoder.
% Same HRTF target as training: SOFA -> FFT -> complex SH -> |Y64*C| -> dB.
% Full-band predictions: vMF on M shared frequencies -> encoder -> PCA.
% Plots only selected TEST subjects; optionally evaluates all 16 TEST subjects.
% Edit SETTINGS only. No files created unless cfg.saveFigures=true.

clear; clc;

%% 0 | SETTINGS
cfg.rootDir = '/Users/one/Study/HRTF modeling /Matlab and datasets/hrtf-vmf-modeling';
cfg.ear = 1;
cfg.fold = 1;
cfg.rank = 32;
cfg.modelFile = '';               % [] or '' = automatic fixed_shared model

cfg.subjectIDs = 72;              % Actual HUTUBS pp IDs from this TEST fold
cfg.nSubjectsToPlot = 2;          % [] above: spread subjects across TEST split
cfg.evaluateAllTest = true;       % RMSE on all 16 TEST subjects (no extra plots)

cfg.mapHz = [1000 6000 12000];    % Spatial-map frequency slices
cfg.directionsDeg = [0 0; 90 0; -90 0]; % Spectra: nearest 64-grid directions
cfg.spectrumViewHz = [200 18000];
cfg.errorMapLimitDb = 20;
cfg.showSpectra = true;
cfg.showSpatial = true;
cfg.saveFigures = false;

%% 1 | LOAD FIXED PCA BASIS AND THE EXACT TRAINED ENCODER
cfg.dataDir = fullfile(fileparts(cfg.rootDir),'HUTUBS','HRIRs');
cfg.vmfFile = fullfile(cfg.rootDir,'resultsbackups','vmf_fixed_K=10_full.mat');
cfg.pcaDir = fullfile(cfg.rootDir,'results', ...
    sprintf('magnitude_db_pca_basis_R%d',cfg.rank));
pcaFile = fullfile(cfg.pcaDir,sprintf('fold_%d_ear_%d.mat',cfg.fold,cfg.ear));
if isempty(cfg.modelFile)
    cfg.modelFile = fullfile(cfg.pcaDir,sprintf( ...
        'vmf_encoder_normal_fixed_shared_fold_%d_ear_%d.mat',cfg.fold,cfg.ear));
end
assert(isfile(pcaFile),'PCA file not found: %s',pcaFile);
assert(isfile(cfg.modelFile),'Trained encoder not found: %s',cfg.modelFile);
assert(isfile(cfg.vmfFile),'vMF file not found: %s',cfg.vmfFile);
assert(isfolder(cfg.dataDir),'SOFA folder not found: %s',cfg.dataDir);
assert(exist('SOFAload','file')~=0 && exist('real_sh_matrix','file')~=0, ...
    'Add SOFAload and real_sh_matrix to the MATLAB path.');
assert(ismember(cfg.ear,1:2) && ismember(cfg.fold,1:6));
assert(cfg.nSubjectsToPlot>=1 && cfg.errorMapLimitDb>0);

T = load(pcaFile,'basis','meanVec','meta');
Q = load(cfg.modelFile,'trained');
assert(isfield(Q,'trained'),'Model file does not contain trained struct.');
net = Q.trained;
meta = T.meta;
assert(strcmp(meta.targetMode,'magnitude_db') && meta.latentDim==cfg.rank && ...
    meta.fold==cfg.fold && meta.ear==cfg.ear && meta.nDirs==64 && ...
    meta.Nfft==4096 && meta.L==16, 'PCA metadata mismatch.');
assert(strcmp(net.runMode,'normal') && strcmp(net.frequencyMode,'fixed_shared'), ...
    'This visual check requires a NORMAL / fixed_shared trained encoder.');
assert(isequal(double(net.testIdx(:)),double(meta.testIdx(:))) && ...
    isequal(double(net.subjectIDs(:)),double(meta.subjectIDs(:))), ...
    'Encoder and PCA test split or subject order differ.');
assert(net.cfg.rank==cfg.rank && net.cfg.M==numel(net.sharedFrequencyIdx) && ...
    abs(double(net.cfg.dbFloor)-double(meta.dbFloor))<1e-12, ...
    'Encoder and PCA settings differ.');
assert(isequal(size(T.basis),[64*2049 cfg.rank]) && ...
    numel(T.meanVec)==64*2049, 'Unexpected fixed PCA dimensions.');

D = load(cfg.vmfFile,'allModels','subjectIDs','frequencies');
[nSubjects,nVmfFreq,nEars] = size(D.allModels);
assert(numel(D.subjectIDs)==nSubjects && cfg.ear<=nEars && ...
    isequal(double(D.subjectIDs(:)),double(meta.subjectIDs(:))), ...
    'HUTUBS subject order does not match PCA / encoder.');
assert(nVmfFreq==2048 && numel(D.frequencies)==2048, ...
    'Expected 2048 vMF bands (FFT bins 2:2049).');

freqHz = double(meta.freqHz(:));
assert(numel(freqHz)==2049 && ...
    max(abs(freqHz(2:end)-double(D.frequencies(:))))<1e-3, ...
    'Saved PCA and vMF use different frequency grids.');
sharedIdx = double(net.sharedFrequencyIdx(:)); % indices into the vMF file
M = numel(sharedIdx);
assert(all(sharedIdx>=1 & sharedIdx<=nVmfFreq & sharedIdx==round(sharedIdx)) ...
    && numel(unique(sharedIdx))==M, 'Invalid saved shared frequency indices.');
observedBins = sharedIdx+1;       % vMF index 1 = FFT bin 2 (DC omitted)
notObserved = true(2049,1);
notObserved(observedBins) = false;

nDirs = double(meta.nDirs);
nFreq = double(meta.nFreq);
dirs64 = double(meta.dirs64);
assert(isequal(size(dirs64),[64 3]),'Missing PCA 64-direction grid.');
[az,el,~] = cart2sph(dirs64(:,1),dirs64(:,2),dirs64(:,3));
Y64 = real_sh_matrix(meta.L,az,el);
azDeg = rad2deg(az(:)); elDeg = rad2deg(el(:));
assert(isequal(size(Y64),[64 (meta.L+1)^2]),'SH basis mismatch.');
assert(all(cfg.mapHz>=0 & cfg.mapHz<=freqHz(end)) && ...
    cfg.spectrumViewHz(1)>=0 && cfg.spectrumViewHz(2)<=freqHz(end) && ...
    cfg.spectrumViewHz(1)<cfg.spectrumViewHz(2), ...
    'Requested plot frequencies are outside 0..Nyquist.');

mapIdx = zeros(1,numel(cfg.mapHz));
for i=1:numel(cfg.mapHz)
    [~,mapIdx(i)] = min(abs(freqHz-cfg.mapHz(i)));
end
assert(numel(unique(mapIdx))==numel(mapIdx), ...
    'Two mapHz entries resolved to the same FFT bin.');
dirIdx = zeros(1,size(cfg.directionsDeg,1));
for i=1:size(cfg.directionsDeg,1)
    azi=deg2rad(cfg.directionsDeg(i,1));
    ele=deg2rad(cfg.directionsDeg(i,2));
    v = [cos(ele)*cos(azi);cos(ele)*sin(azi);sin(ele)];
    [~,dirIdx(i)] = max(dirs64*v);
end

testIDs = double(meta.testIDs(:));
if isempty(cfg.subjectIDs)
    sel = unique(round(linspace(1,numel(testIDs), ...
        min(cfg.nSubjectsToPlot,numel(testIDs)))),'stable');
    plotIDs = testIDs(sel);
else
    plotIDs = double(cfg.subjectIDs(:));
    assert(all(ismember(plotIDs,testIDs)), ...
        'cfg.subjectIDs must be HUTUBS IDs from this fold TEST split.');
end
assert(numel(unique(plotIDs))==numel(plotIDs),'Repeated subject ID.');
if cfg.evaluateAllTest
    evalIDs = testIDs;          % Includes the plotted subjects
else
    evalIDs = plotIDs;
end
fprintf('ENCODER VISUAL CHECK | ear=%d | fold=%d | R=%d | M=%d fixed_shared\n', ...
    cfg.ear,cfg.fold,cfg.rank,M);
fprintf('  TEST subjects: %d | plotted pp IDs: %s\n',numel(evalIDs), ...
    mat2str(plotIDs(:).'));
fprintf('  Map bins Hz: %s | observed among them: %s\n', ...
    mat2str(round(freqHz(mapIdx),1).'),mat2str(ismember(mapIdx,observedBins)));
fprintf('  Encoder checkpoint: epoch %d\n',net.bestEpoch);

%% 2 | EVALUATE ORIGINAL / PCA ORACLE / ENCODER / MEAN ON SAME SUBJECTS
% Each subject uses the SAME saved set of M observed vMF bands.
% Oracle alone uses the full original test HRTF for its PCA coefficients.
% Encoder receives NO full HRTF; original is used only as test target.
rmse = zeros(numel(evalIDs),4);  % [baseline,oracle,encoder,subjectID]
rmseObs = zeros(numel(evalIDs),2); % [oracle, encoder] on observed bins
rmseMissing = zeros(numel(evalIDs),2); % [oracle, encoder] on missing bins
for t=1:numel(evalIDs)
    subjectID = evalIDs(t);
    subjIdx = find(double(D.subjectIDs(:))==subjectID,1);
    assert(~isempty(subjIdx),'Subject %d missing in vMF dataset.',subjectID);
    original = loadOriginalMagnitude(cfg.dataDir,subjectID,cfg.ear, ...
        meta.Nfft,meta.L,Y64,nFreq,meta.fs,meta.dbFloor);

    gtVec = original(:);
    mu = single(T.meanVec(:));
    B = single(T.basis);
    oracle = reshape(mu+B*(B.'*(gtVec-mu)),nDirs,nFreq);
    baseline = reshape(mu,nDirs,nFreq);
    [zNorm,enc] = predictOneSubject(D,subjIdx,cfg.ear,sharedIdx, ...
        net.params,net.latentScale,mu,B,nDirs,nFreq);

    errMean = double(baseline)-double(original);
    errPca = double(oracle)-double(original);
    errEnc = double(enc)-double(original);
    rmse(t,:) = [sqrt(mean(errMean(:).^2)),sqrt(mean(errPca(:).^2)), ...
        sqrt(mean(errEnc(:).^2)),subjectID];
    rmseObs(t,:) = [sqrt(mean(errPca(:,observedBins).^2,'all')), ...
        sqrt(mean(errEnc(:,observedBins).^2,'all'))];
    rmseMissing(t,:) = [sqrt(mean(errPca(:,notObserved).^2,'all')), ...
        sqrt(mean(errEnc(:,notObserved).^2,'all'))];

    fprintf('  pp%d | mean %.3f | PCA oracle %.3f | encoder %.3f dB', ...
        subjectID,rmse(t,1),rmse(t,2),rmse(t,3));
    fprintf(' | encoder observed %.3f / missing %.3f dB\n', ...
        rmseObs(t,2),rmseMissing(t,2));
    assert(all(isfinite(zNorm(:))) && all(isfinite(rmse(t,:))), ...
        'Nonfinite network output or reconstruction error.');

    if ~ismember(subjectID,plotIDs)
        continue
    end
    %% 3 | SPECTRA: ORIGINAL, PCA ORACLE, ENCODER, MEAN
    if cfg.showSpectra
        nView=size(cfg.directionsDeg,1);
        figSpec=figure('Color','w','Name',sprintf('Encoder spectra | pp%d',subjectID), ...
            'Position',[80 80 1450 680]);
        lay=tiledlayout(2,nView,'TileSpacing','compact','Padding','compact');
        for q=1:nView
            d=dirIdx(q);
            ax=nexttile(lay,q);
            plot(ax,freqHz,double(original(d,:)),'k','LineWidth',1.45); hold(ax,'on');
            plot(ax,freqHz,double(oracle(d,:)),'Color',[0 .45 .85],'LineWidth',1.05);
            plot(ax,freqHz,double(enc(d,:)),'Color',[.90 .25 .16],'LineWidth',1.2);
            plot(ax,freqHz,double(baseline(d,:)),'--', ...
                'Color',[.45 .45 .45],'LineWidth',0.8);
            hold(ax,'off'); grid(ax,'on'); xlim(ax,cfg.spectrumViewHz);
            title(ax,sprintf('pp%d | az %.1f, el %.1f deg', ...
                subjectID,azDeg(d),elDeg(d)));
            xlabel(ax,'Frequency (Hz)'); ylabel(ax,'Magnitude (dB)');
            if q==1
                legend(ax,{'Original','PCA oracle','vMF encoder','Mean HRTF'}, ...
                    'Location','best');
            end
            ax=nexttile(lay,nView+q);
            plot(ax,freqHz,abs(errPca(d,:)),'Color',[0 .45 .85], ...
                'LineWidth',1.0); hold(ax,'on');
            plot(ax,freqHz,abs(errEnc(d,:)),'Color',[.90 .25 .16], ...
                'LineWidth',1.0);
            hold(ax,'off'); grid(ax,'on'); xlim(ax,cfg.spectrumViewHz);
            title(ax,'Absolute error: PCA vs encoder');
            xlabel(ax,'Frequency (Hz)'); ylabel(ax,'|Error| (dB)');
        end
        title(lay,sprintf('HRTF SPECTRA | pp%d | test | ear%d fold%d | R=%d M=%d', ...
            subjectID,cfg.ear,cfg.fold,cfg.rank,M));
        if cfg.saveFigures
            exportgraphics(figSpec,fullfile(cfg.pcaDir,sprintf( ...
                'encoder_spectra_pp%d_fold%d_ear%d.png',subjectID,cfg.fold,cfg.ear)), ...
                'Resolution',150);
        end
    end

    %% 4 | SPATIAL MAPS AT SELECTED FREQUENCIES
    if cfg.showSpatial
        nMaps=numel(mapIdx);
        figMap=figure('Color','w','Name',sprintf('Encoder spatial | pp%d',subjectID), ...
            'Position',[70 50 1530 1010]);
        lay=tiledlayout(5,nMaps,'TileSpacing','compact','Padding','compact');
        for q=1:nMaps
            f=mapIdx(q);
            vals=[double(original(:,f));double(oracle(:,f));double(enc(:,f))];
            magLim=[min(vals)-1 max(vals)+1];
            if magLim(2)<=magLim(1), magLim=magLim+[-1 1]; end
            labelHz=sprintf('%.0f Hz',freqHz(f));
            if ismember(f,observedBins)
                labelHz=[labelHz ' [observed]'];
            end
            drawMap(nexttile(lay,q),azDeg,elDeg,double(original(:,f)), ...
                magLim,['Original | ' labelHz],false);
            drawMap(nexttile(lay,nMaps+q),azDeg,elDeg,double(oracle(:,f)), ...
                magLim,['PCA oracle | ' labelHz],false);
            drawMap(nexttile(lay,2*nMaps+q),azDeg,elDeg,double(enc(:,f)), ...
                magLim,['Encoder | ' labelHz],false);
            ep=sqrt(mean(errPca(:,f).^2));
            en=sqrt(mean(errEnc(:,f).^2));
            drawMap(nexttile(lay,3*nMaps+q),azDeg,elDeg,abs(errPca(:,f)), ...
                [0 cfg.errorMapLimitDb],sprintf('|PCA error| %.2f dB RMSE',ep),true);
            drawMap(nexttile(lay,4*nMaps+q),azDeg,elDeg,abs(errEnc(:,f)), ...
                [0 cfg.errorMapLimitDb],sprintf('|Encoder error| %.2f dB RMSE',en),true);
        end
        title(lay,sprintf('SPATIAL MAPS | pp%d | ear%d fold%d | 64 directions', ...
            subjectID,cfg.ear,cfg.fold));
        if cfg.saveFigures
            exportgraphics(figMap,fullfile(cfg.pcaDir,sprintf( ...
                'encoder_maps_pp%d_fold%d_ear%d.png',subjectID,cfg.fold,cfg.ear)), ...
                'Resolution',150);
        end
    end
end

fprintf('\nSUMMARY | %d TEST subjects, full-band 64 directions x 2049 bins:\n',size(rmse,1));
pooled = sqrt(mean(rmse(:,1:3).^2,1));
fprintf('  Mean baseline %.3f dB | PCA oracle %.3f dB | Encoder %.3f dB\n', ...
    pooled(1),pooled(2),pooled(3));
fprintf('  OBSERVED %d bins: PCA %.3f | Encoder %.3f dB\n', ...
    M,sqrt(mean(rmseObs(:,1).^2)),sqrt(mean(rmseObs(:,2).^2)));
fprintf('  NOT OBSERVED %d bins: PCA %.3f | Encoder %.3f dB\n', ...
    sum(notObserved),sqrt(mean(rmseMissing(:,1).^2)), ...
    sqrt(mean(rmseMissing(:,2).^2)));
if cfg.evaluateAllTest && isfield(net,'testStats') && ...
        isstruct(net.testStats) && isfield(net.testStats,'rmseDb')
    savedRmse=double(net.testStats.rmseDb);
    fprintf('  Saved training-log TEST encoder RMSE: %.3f dB\n',savedRmse);
    if abs(savedRmse-pooled(3))>0.05
        warning('Visual-check RMSE differs from saved model TEST RMSE. Check preprocessing.');
    end
end
fprintf('DONE. Trained encoder and PCA basis were not changed.\n');

%% LOCAL FUNCTIONS
function Mdb=loadOriginalMagnitude(dataDir,id,ear,Nfft,L,Y64,nFreq,fs,dbFloor)
    file=fullfile(dataDir,sprintf('pp%d_HRIRs_measured.sofa',id));
    if ~isfile(file)
        file=fullfile(dataDir,sprintf('pp%03d_HRIRs_measured.sofa',id));
    end
    assert(isfile(file),'Missing SOFA for subject pp%d.',id);
    sofa=SOFAload(file);
    assert(abs(double(sofa.Data.SamplingRate)-double(fs))<1e-3, ...
        'SOFA sample rate is inconsistent with saved PCA.');
    pos=double(sofa.SourcePosition(:,1:2));
    Ymeas=real_sh_matrix(L,deg2rad(pos(:,1)),deg2rad(pos(:,2)));
    h=squeeze(sofa.Data.IR(:,ear,:));
    assert(size(h,1)==size(Ymeas,1),'SOFA direction count mismatch.');
    H=fft(double(h),Nfft,2);
    C=Ymeas\H(:,1:nFreq);
    Mdb=single(20*log10(max(abs(Y64*C),double(dbFloor))));
    assert(isequal(size(Mdb),[size(Y64,1),nFreq]) && ...
        all(isfinite(Mdb(:))),'Invalid HRTF target.');
end

function [zNorm,Mdb]=predictOneSubject(D,s,ear,freqIdx,p,latentScale,mu,B,nDirs,nFreq)
    K=10;
    M=numel(freqIdx);
    X=zeros(5,K,M,'single');
    aux=zeros(3,M,'single');
    maxHz=double(max(D.frequencies(:)));
    for j=1:M
        f=freqIdx(j);
        m=D.allModels{s,f,ear};
        assert(~isempty(m),'Missing vMF model s=%d, f=%d, ear=%d.',s,f,ear);
        pi=single(m.pi(:)); mus=single(m.mu); kap=single(m.kappa(:));
        assert(numel(pi)==K && isequal(size(mus),[K 3]) && numel(kap)==K, ...
            'Unexpected vMF input shape.');
        X(:,:,j)=[pi.';mus.';log1p(kap).'];
        fHz=double(D.frequencies(f));
        aux(:,j)=single([fHz/maxHz;log1p(fHz)/log1p(maxHz); ...
            log1p(double(m.scale))]);
    end
    % Numerically equivalent to forwardSparse in the training script.
    % Saved weights are plain single matrices; no dlarray is necessary.
    psi=p.encoder.psi; phi=p.encoder.phi;
    pairIn=zeros(11,K,K,M,'single');
    for j=1:M
        muDir=X(2:4,:,j);
        g=muDir.'*muDir;
        vk=repmat(reshape(X(:,:,j),[5 K 1]),[1 1 K]);
        vj=repmat(reshape(X(:,:,j),[5 1 K]),[1 K 1]);
        pairIn(:,:,:,j)=cat(1,vk,vj,reshape(g,[1 K K]));
    end
    psiOut=mlpNumeric(reshape(pairIn,11,[]),psi);
    dPsi=size(psiOut,1);
    psiOut=reshape(psiOut,[dPsi K K M]);
    interactions=sum(psiOut,3);
    phiIn=[reshape(X,5,[]);reshape(interactions,dPsi,[])];
    phiOut=mlpNumeric(phiIn,phi);
    componentZ=reshape(phiOut,[size(phiOut,1),K,M]);
    bandZ=reshape(mean(componentZ,2),[size(phiOut,1),M]);
    bandF=mlpNumeric([bandZ;aux],p.band);
    pooled=mean(bandF,2);
    zNorm=mlpNumeric(pooled,p.head);
    Mdb=reshape(mu+B*(single(latentScale)*single(zNorm)),nDirs,nFreq);
end

function Y=mlpNumeric(X,p)
    Y=single(p.W2)*max(single(p.W1)*single(X)+single(p.b1),0)+single(p.b2);
end

function drawMap(ax,azDeg,elDeg,values,lims,label,isError)
    scatter(ax,azDeg,elDeg,60,values,'filled');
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
