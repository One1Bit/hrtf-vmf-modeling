% vMF-only -> fixed R64 PCA | M64 | held-out HRTF reconstruction.
% SECTION 1: reconstruct and evaluate one subject in a chosen TEST fold.
% SECTION 2: plot the stored result ONLY (can be run again independently).
%
% Identical target to the six-fold evaluation:
% SOFA HRIR -> FFT4096 -> real SH order16 -> magnitude on 64 directions.
% PCA is pre-trained on 70 TRAIN subjects. Lambda is chosen on 10 VAL
% subjects; 16 TEST subjects are used for diagnostic example selection.
% Original vMF normalization is computed on the FITTING directions.
% No fitting/training, no file saves, no figures in Section 1.

%% SECTION 1 | RECONSTRUCTION AND METRICS
clear; clc;

cfg.rootDir = '/Users/one/Study/HRTF modeling /Matlab and datasets/hrtf-vmf-modeling';
cfg.fold = 1;                 % 1:6
cfg.ear = 1;                  % 1 or 2
cfg.M = 64;                   % Fixed experiment
cfg.rank = 64;                % Fixed PCA rank
cfg.rangeHz = [200 18000];   % Or [2000 10000], if selections exist
cfg.lambdas = [0 0.01 0.03 0.1 0.3 1 3 10 30 100 300 1000];
cfg.highModePenalty = 20;    % Same as the six-fold benchmark
cfg.example = 'median';       % 'median', 'best', 'worst', or 'manual'
cfg.subjectID = [];          % Actual pp ID, required only for 'manual'

% Plot-only settings: used in SECTION 2; no plotting in SECTION 1.
cfg.spectrumHz = [200 18000];
cfg.spectrumDirectionsDeg = [0 0; 90 0; 180 0]; % [az,el] degrees
cfg.spatialHz = [3000 8000];  % Nearest two OBSERVED vMF frequencies
cfg.spatialColorDb = [-45 15];
cfg.heatmapColorDb = [-55 15];
cfg.errorColorDb = [0 20];
cfg.showSpatialFigure = false;  % Set true for the optional 3D figure

cfg.vmfFile = fullfile(cfg.rootDir,'resultsbackups','vmf_fixed_K=10_full.mat');
cfg.dataDir = fullfile(fileparts(cfg.rootDir),'HUTUBS','HRIRs');
cfg.pcaFile = fullfile(cfg.rootDir,'results', ...
    'magnitude_linear_nmse_pca_basis_R64', ...
    sprintf('fold_%d_ear_%d.mat',cfg.fold,cfg.ear));
cfg.selectionFile = fullfile(cfg.rootDir,'results','vmf_fixed_frequency', ...
    sprintf('frequency_%g_%g_M%d_fold%d_ear%d.mat', ...
    cfg.rangeHz(1),cfg.rangeHz(2),cfg.M,cfg.fold,cfg.ear));

assert(ismember(cfg.fold,1:6) && ismember(cfg.ear,1:2) && ...
    cfg.M==64 && cfg.rank==64 && cfg.highModePenalty>=1, ...
    'Unsupported fold/ear/M/rank settings.');
assert(all(isfinite(cfg.lambdas)) && all(cfg.lambdas>=0) && ...
    any(cfg.lambdas==0),'Invalid lambda grid.');
assert(isfile(cfg.pcaFile),'Missing PCA R64 basis: %s',cfg.pcaFile);
assert(isfile(cfg.selectionFile),'Missing M64 selection: %s',cfg.selectionFile);
assert(isfile(cfg.vmfFile) && isfolder(cfg.dataDir), ...
    'Missing vMF MAT or SOFA folder.');
assert(exist('SOFAload','file')~=0 && exist('real_sh_matrix','file')~=0 && ...
    exist('fibonacci_sphere','file')~=0, ...
    'Add SOFAload, real_sh_matrix, fibonacci_sphere to MATLAB path.');

P = load(cfg.pcaFile,'basis','meanVec','meta');
S = load(cfg.selectionFile,'selection');
D = load(cfg.vmfFile,'allModels','subjectIDs','frequencies','freqBins','dirs');
pm = P.meta;
sel = S.selection;
subjects = double(D.subjectIDs(:));
trainIdx = double(pm.trainIdx(:));
valIdx = double(pm.valIdx(:));
testIdx = double(pm.testIdx(:));
B = double(P.basis);
mu = double(P.meanVec(:));
fftHz = double(pm.freqHz(:));
fitDirs = double(D.dirs);
[dirs64,az64,el64] = fibonacci_sphere(64);
Y64 = real_sh_matrix(16,az64,el64);
assert(numel(subjects)==96 && isequal(size(D.allModels),[96 2048 2]) && ...
    isequal(size(dirs64),[64 3]) && isequal(size(Y64),[64 289]) && ...
    isequal(size(B),[64*2049 64]) && numel(mu)==64*2049 && ...
    numel(fftHz)==2049 && norm(B'*B-eye(64),'fro')<1e-3, ...
    'Invalid vMF, HRTF, or PCA basis dimensions.');
assert(strcmp(char(pm.targetMode),'magnitude_linear_nmse') && ...
    pm.latentDim==64 && pm.fold==cfg.fold && pm.ear==cfg.ear && ...
    numel(trainIdx)==70 && numel(valIdx)==10 && numel(testIdx)==16 && ...
    isempty(intersect(trainIdx,valIdx)) && ...
    isempty(intersect(trainIdx,testIdx)) && ...
    isempty(intersect(valIdx,testIdx)) && ...
    isequal(double(pm.subjectIDs(:)),subjects) && ...
    max(abs(double(pm.dirs64(:))-double(dirs64(:))))<1e-10, ...
    'PCA metadata, split or directions mismatch.');

% Reuse the SAME selection validation as the successful six-fold R64 test.
% Normalize vMF frequency-bin metadata to a COLUMN before indexing.
% MATLAB can preserve the original vector orientation in vector indexing,
% making isequal(row, column) fail despite identical index values.
% Check each field separately to identify any real incompatibility.
vmfIdx = double(sel.vmfIdx(:));
fftBins = double(sel.fftBins(:));
selectedHz = double(sel.freqHz(:));
sourceHz = double(D.frequencies(:));
sourceBins = double(D.freqBins(:));
assert(sel.fold==cfg.fold && sel.ear==cfg.ear && sel.M==cfg.M, ...
    'Wrong fold, ear or M in selection file: %s',cfg.selectionFile);
assert(isequal(double(sel.rangeHz(:)),double(cfg.rangeHz(:))), ...
    'Range mismatch in selection file: %s',cfg.selectionFile);
assert(isequal(double(sel.trainIdx(:)),trainIdx) && ...
    isequal(double(sel.trainSubjectIDs(:)),subjects(trainIdx)), ...
    'Selection uses another TRAIN split. File: %s',cfg.selectionFile);
assert(numel(vmfIdx)==cfg.M && numel(fftBins)==cfg.M && ...
    numel(selectedHz)==cfg.M && numel(unique(vmfIdx))==cfg.M && ...
    numel(unique(fftBins))==cfg.M && all(diff(vmfIdx)>0) && ...
    all(vmfIdx==round(vmfIdx)) && all(vmfIdx>=1 & vmfIdx<=numel(sourceHz)) && ...
    all(fftBins==round(fftBins)) && all(fftBins>=2 & fftBins<=numel(fftHz)), ...
    'Invalid frequency indices in selection: %s',cfg.selectionFile);
assert(isequal(fftBins,vmfIdx+1) && isequal(sourceBins(vmfIdx),fftBins), ...
    'Saved FFT-bin indices differ from vMF indices + 1 in %s',cfg.selectionFile);
assert(all(selectedHz>=cfg.rangeHz(1) & selectedHz<=cfg.rangeHz(2)) && ...
    max(abs(sourceHz(vmfIdx)-selectedHz))<0.05 && ...
    max(abs(fftHz(fftBins)-selectedHz))<0.05, ...
    'Frequency grids do not align in selection: %s',cfg.selectionFile);
fprintf('Loaded M%d frequencies, %.1f-%.1f Hz | %s\n', ...
    cfg.M,min(selectedHz),max(selectedHz),cfg.selectionFile);

% Flatten layout: 64 spatial directions consecutive for each FFT bin.
obsRows = reshape(bsxfun(@plus,(fftBins.'-1)*64,(1:64).'),[],1);
BS = B(obsRows,:);
G = BS.'*BS;
s = trace(G)/64;
assert(isfinite(s) && s>0,'Invalid PCA observation matrix.');
reg = diag([ones(32,1);cfg.highModePenalty*ones(32,1)]);

% Validate lambda on exactly the 10 subjects in this fold's VAL split.
gtVal = double(loadTargets(cfg.dataDir,subjects,valIdx,cfg.ear,Y64, ...
    double(pm.dbFloor),double(pm.fs)));
vmfVal = buildObserved(D,valIdx,cfg.ear,vmfIdx,fitDirs,double(dirs64));
Qval = BS.'*(vmfVal-mu(obsRows));
zValGT = B.'*(gtVal-mu);
valOracleSSE = max(0,sum((gtVal-mu).^2,1)-sum(zValGT.^2,1));
valEnergy = sum(gtVal.^2,1);
valCurve = zeros(numel(cfg.lambdas),1);
for j=1:numel(cfg.lambdas)
    alpha = cfg.lambdas(j)/s;
    z = (reg+alpha*G)\(alpha*Qval);
    valCurve(j) = mean(100*(valOracleSSE+sum((z-zValGT).^2,1))./valEnergy);
end
[valNMSE,bestJ] = min(valCurve);
chosenLambda = cfg.lambdas(bestJ);
if bestJ==numel(cfg.lambdas)
    fprintf('NOTE: best VAL lambda is at the maximum grid boundary.\n');
end
clear gtVal vmfVal Qval zValGT valOracleSSE valEnergy

% Hyperparameter frozen. Evaluate all 16 held-out TEST subjects.
gtTest = double(loadTargets(cfg.dataDir,subjects,testIdx,cfg.ear,Y64, ...
    double(pm.dbFloor),double(pm.fs)));
vmfTest = buildObserved(D,testIdx,cfg.ear,vmfIdx,fitDirs,double(dirs64));
alpha = chosenLambda/s;
Qtest = BS.'*(vmfTest-mu(obsRows));
zPred = (reg+alpha*G)\(alpha*Qtest);
zOracle = B.'*(gtTest-mu);
Etest = sum(gtTest.^2,1);
oracleSSE = max(0,sum((gtTest-mu).^2,1)-sum(zOracle.^2,1));
testNMSE = 100*(oracleSSE+sum((zPred-zOracle).^2,1))./Etest;
oracleNMSE = 100*oracleSSE./Etest;

% Select visualization case ONLY; model and lambda are unchanged.
[~,sortedCases] = sort(testNMSE,'ascend');
fprintf('TEST examples: best pp%d %.3f%% | median pp%d %.3f%% | worst pp%d %.3f%%\n', ...
    subjects(testIdx(sortedCases(1))),testNMSE(sortedCases(1)), ...
    subjects(testIdx(sortedCases(8))),testNMSE(sortedCases(8)), ...
    subjects(testIdx(sortedCases(end))),testNMSE(sortedCases(end)));
switch lower(cfg.example)
    case 'median'
        [~,order] = sort(testNMSE,'ascend');
        exampleCol = order(ceil(numel(order)/2));
    case 'best'
        [~,exampleCol] = min(testNMSE);
    case 'worst'
        [~,exampleCol] = max(testNMSE);
    case 'manual'
        assert(isscalar(cfg.subjectID) && isnumeric(cfg.subjectID), ...
            'Set cfg.subjectID to an actual TEST pp ID.');
        exampleCol = find(subjects(testIdx)==cfg.subjectID,1);
        assert(~isempty(exampleCol), ...
            'pp%d is not in TEST of fold%d, ear%d.',cfg.subjectID,cfg.fold,cfg.ear);
    otherwise
        error('cfg.example must be median, best, worst or manual.');
end
sid = subjects(testIdx(exampleCol));
GT = reshape(gtTest(:,exampleCol),64,2049);
Pred = reshape(mu+B*zPred(:,exampleCol),64,2049);
Oracle = reshape(mu+B*zOracle(:,exampleCol),64,2049);
vMF = reshape(vmfTest(:,exampleCol),64,64);
obsGT = GT(:,fftBins);
obsPred = Pred(:,fftBins);
obsNMSE = 100*sum((obsPred(:)-obsGT(:)).^2)/sum(obsGT(:).^2);
vmfNMSE = 100*sum((vMF(:)-obsGT(:)).^2)/sum(obsGT(:).^2);

fprintf('\nR64 / M64 | input %g-%g Hz | ear%d fold%d\n', ...
    cfg.rangeHz(1),cfg.rangeHz(2),cfg.ear,cfg.fold);
fprintf('VAL %.3f%% | lambda %g | TEST mean %.3f%% (SD %.3f%%)\n', ...
    valNMSE,chosenLambda,mean(testNMSE),std(testNMSE));
fprintf('TEST pp IDs: %s\n',mat2str(subjects(testIdx).'));
fprintf('Chosen example: pp%d [%s] | TEST NMSE %.3f%% | Oracle %.3f%%\n', ...
    sid,cfg.example,testNMSE(exampleCol),oracleNMSE(exampleCol));
fprintf('Observed bins: prediction NMSE %.3f%% | raw vMF NMSE %.3f%%\n', ...
    obsNMSE,vmfNMSE);
fprintf('Negative predicted magnitudes: %.2f%% (clipped ONLY for dB plots)\n', ...
    100*nnz(Pred<0)/numel(Pred));

% The only variable needed by the visualization section (besides cfg).
viz = struct('sid',sid,'fold',cfg.fold,'ear',cfg.ear, ...
    'rangeHz',cfg.rangeHz,'lambda',chosenLambda,'valNMSE',valNMSE, ...
    'testNMSE',testNMSE(exampleCol),'oracleNMSE',oracleNMSE(exampleCol), ...
    'GT',GT,'Pred',Pred,'Oracle',Oracle,'vMF',vMF, ...
    'fftHz',fftHz,'selectedHz',selectedHz,'fftBins',fftBins, ...
    'dirs64',double(dirs64),'dbFloor',double(pm.dbFloor));
clear P S D B mu pm sel gtTest vmfTest zPred zOracle GT Pred Oracle vMF

%% SECTION 2 | VISUALIZATION (run separately after Section 1)
% This section does NOT recompute predictions, refit PCA, or reload SOFA.
assert(exist('viz','var')==1 && isstruct(viz), ...
    'Run SECTION 1 first to create viz in the MATLAB workspace.');

hz = viz.fftHz(:).';
gtDb = magToDb(viz.GT,viz.dbFloor);
prDb = magToDb(viz.Pred,viz.dbFloor);
orDb = magToDb(viz.Oracle,viz.dbFloor);
vmfDb = magToDb(viz.vMF,viz.dbFloor);
[azRad,elRad] = cart2sph(viz.dirs64(:,1),viz.dirs64(:,2),viz.dirs64(:,3));
azDeg = rad2deg(azRad);
elDeg = rad2deg(elRad);

% FIGURE 1 | Spectra at three directions; prediction vs oracle error below.
fig1 = figure('Color','w','Name',sprintf('HRTF spectra pp%d',viz.sid), ...
    'Position',[80 80 1500 720]);
t1 = tiledlayout(fig1,2,3,'TileSpacing','compact','Padding','compact');
for j=1:3
    az = deg2rad(cfg.spectrumDirectionsDeg(j,1));
    el = deg2rad(cfg.spectrumDirectionsDeg(j,2));
    direction = [cos(el)*cos(az);cos(el)*sin(az);sin(el)];
    [~,d] = max(viz.dirs64*direction);

    ax=nexttile(t1,j);
    plot(ax,hz,gtDb(d,:),'k-','LineWidth',1.45);hold(ax,'on');
    plot(ax,hz,prDb(d,:),'r-','LineWidth',1.0);
    plot(ax,hz,orDb(d,:),'b--','LineWidth',1.1);
    plot(ax,viz.selectedHz,vmfDb(d,:),'g.','MarkerSize',10);
    hold(ax,'off');grid(ax,'on');xlim(ax,cfg.spectrumHz);
    xlabel(ax,'Hz');ylabel(ax,'Magnitude (dB)');
    title(ax,sprintf('Az %.0f°, El %.0f°',azDeg(d),elDeg(d)));
    if j==1
        legend(ax,{'GT','vMF-PCA','PCA Oracle','Observed vMF'}, ...
            'Location','best');
    end

    ax=nexttile(t1,3+j);
    plot(ax,hz,abs(prDb(d,:)-gtDb(d,:)),'r-','LineWidth',1.0);hold(ax,'on');
    plot(ax,hz,abs(orDb(d,:)-gtDb(d,:)),'b--','LineWidth',1.0);
    hold(ax,'off');grid(ax,'on');xlim(ax,cfg.spectrumHz);
    xlabel(ax,'Hz');ylabel(ax,'Absolute error (dB)');
    if j==1,legend(ax,{'vMF-PCA','Oracle'},'Location','best');end
end
title(t1,sprintf('pp%d | Ear%d Fold%d | R64 M64 | NMSE %.3f%% vs Oracle %.3f%%', ...
    viz.sid,viz.ear,viz.fold,viz.testNMSE,viz.oracleNMSE));

% FIGURE 2 | Full-band magnitude maps sorted by azimuth (not spatial grid).
[~,sortDir] = sortrows([azDeg elDeg],[1 2]);
fig2=figure('Color','w','Name',sprintf('HRTF spectral maps pp%d',viz.sid), ...
    'Position',[100 95 1450 770]);
t2=tiledlayout(fig2,2,2,'TileSpacing','compact','Padding','compact');
maps={gtDb,prDb,orDb,abs(prDb-gtDb)};
mapTitles={'Ground truth (dB)','vMF-PCA R64 (dB)', ...
    'PCA Oracle (dB)','|Prediction - GT| (dB)'};
for j=1:4
    ax=nexttile(t2,j);
    imagesc(ax,hz,1:64,maps{j}(sortDir,:));
    set(ax,'YDir','normal');xlim(ax,cfg.spectrumHz);
    if j<4,caxis(ax,cfg.heatmapColorDb);else,caxis(ax,cfg.errorColorDb);end
    colorbar(ax);
    xlabel(ax,'Frequency (Hz)');ylabel(ax,'Directions (sorted by azimuth)');
    title(ax,mapTitles{j});
end
title(t2,sprintf('Full-band reconstruction | pp%d',viz.sid));

% FIGURE 3 | Spatial vMF / GT / prediction at two OBSERVED frequencies.
% Only 6 small scatter plots, no interpolation or dense sphere mesh.
if cfg.showSpatialFigure
    fig3=figure('Color','w','Name',sprintf('HRTF spatial maps pp%d',viz.sid), ...
        'Position',[120 105 1450 700]);
    t3=tiledlayout(fig3,2,3,'TileSpacing','compact','Padding','compact');
    for r=1:2
        [~,m] = min(abs(viz.selectedHz-cfg.spatialHz(r)));
        k = viz.fftBins(m);
        vals={gtDb(:,k),vmfDb(:,m),prDb(:,k)};
        names={'GT','Raw vMF K10','Reconstruction'};
        for c=1:3
            ax=nexttile(t3,(r-1)*3+c);
            scatter3(ax,viz.dirs64(:,1),viz.dirs64(:,2),viz.dirs64(:,3), ...
                48,vals{c},'filled');
            axis(ax,'equal');axis(ax,'off');view(ax,40,22);
            caxis(ax,cfg.spatialColorDb);
            if c==3,colorbar(ax);end
            title(ax,sprintf('%s | %.0f Hz',names{c},viz.selectedHz(m)));
        end
    end
    title(t3,sprintf('Observed-frequency directional magnitude | pp%d | dB',viz.sid));
end

%% LOCAL FUNCTIONS
function A=loadTargets(dataDir,subjectIDs,ids,ear,Y64,floorMag,fs)
    A=zeros(64*2049,numel(ids),'single');
    oldPositions=[]; Ym=[];
    for i=1:numel(ids)
        sid=double(subjectIDs(ids(i)));
        file=fullfile(dataDir,sprintf('pp%d_HRIRs_measured.sofa',sid));
        if ~isfile(file)
            file=fullfile(dataDir,sprintf('pp%03d_HRIRs_measured.sofa',sid));
        end
        assert(isfile(file),'Missing SOFA pp%d.',sid);
        sofa=SOFAload(file);
        assert(abs(double(sofa.Data.SamplingRate)-double(fs))<1e-3, ...
            'Sampling rate mismatch at pp%d.',sid);
        positions=double(sofa.SourcePosition(:,1:2));
        if ~isequal(positions,oldPositions)
            Ym=real_sh_matrix(16,deg2rad(positions(:,1)),deg2rad(positions(:,2)));
            oldPositions=positions;
        end
        ir=squeeze(sofa.Data.IR(:,ear,:));
        H=fft(double(ir),4096,2);
        sh=Ym\H(:,1:2049);
        mag=max(abs(Y64*sh),floorMag);
        assert(isequal(size(mag),[64 2049]) && all(isfinite(mag(:))));
        A(:,i)=single(mag(:));
    end
end

function y=buildObserved(D,ids,ear,vmfIdx,fitDirs,dirs64)
    M=numel(vmfIdx);N=numel(ids);
    y=zeros(64*M,N);
    for i=1:N
        for m=1:M
            vm=D.allModels{ids(i),vmfIdx(m),ear};
            block=(m-1)*64+(1:64);
            y(block,i)=vmfMagnitude64(vm,fitDirs,dirs64);
        end
    end
end

function y=vmfMagnitude64(vm,fitDirs,dirs64)
    % EXACT original normalization: model.scale / sum over FITTING directions.
    assert(~isempty(vm),'Missing fitted vMF model.');
    p=double(vm.pi(:).');k=double(vm.kappa(:).');
    centers=double(vm.mu);scale=double(vm.scale);
    K=numel(k);
    assert(K==10 && isequal(size(centers),[K 3]) && ...
        all(p>=0) && all(k>=0) && isfinite(scale));
    logC=-log(4*pi)*ones(1,K);
    ok=k>=1e-8;
    logSinh=k(ok)-log(2)+log1p(-exp(-2*k(ok)));
    logC(ok)=log(k(ok))-log(4*pi)-logSinh;
    w=log(max(p,realmin))+logC;
    Vfit=exp(bsxfun(@plus,(fitDirs*centers.').*k,w));
    V64=exp(bsxfun(@plus,(dirs64*centers.').*k,w));
    normalizer=sum(Vfit(:));
    assert(isfinite(normalizer) && normalizer>0,'Invalid vMF fitting normalizer.');
    y=scale*sum(V64,2)/normalizer;
    assert(isequal(size(y),[64 1]) && all(isfinite(y(:))));
end

function y=magToDb(x,floorMag)
    % Signed PCA magnitudes are clipped ONLY for visualization.
    y=20*log10(max(double(x),double(floorMag)));
end
