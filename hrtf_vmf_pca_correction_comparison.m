% vMF-aware PCA correction: R32 vs R64, M32 vs M128.
% VALIDATION ONLY. No neural training, no PCA fitting, no files written.
% Uses saved vmf_fixed_pca.m checkpoints and ORIGINAL vMF fit-grid scaling.
% Frequency weights are estimated using TRAIN subjects only.
% Choosing the best lambda on validation is exploratory (not an independent test).

clear; clc;

cfg.rootDir = '/Users/one/Study/HRTF modeling /Matlab and datasets/hrtf-vmf-modeling';
cfg.fold = 1;
cfg.ear = 1;
cfg.rangeHz = [200 18000];
cfg.Mlist = [32 128];
cfg.lambdas = [0 0.01 0.03 0.1 0.3 1 3 10 30 100];
cfg.r64ExtraPenalty = 20;    % Additional PCA modes 33:64: stronger shrinkage
cfg.weightBounds = [0.25 4]; % Cap train-derived relative frequency reliability
cfg.makePlot = true;

assert(isequal(cfg.Mlist,[32 128]),'This comparison expects M32 and M128.');
assert(all(isfinite(cfg.lambdas)) && all(cfg.lambdas>=0) && ...
    any(cfg.lambdas==0) && any(cfg.lambdas==10), ...
    'Lambda grid must contain 0 and 10.');
assert(cfg.r64ExtraPenalty>=1 && all(cfg.weightBounds>0) && ...
    cfg.weightBounds(1)<=1 && cfg.weightBounds(2)>=1);
assert(exist('SOFAload','file')~=0 && exist('real_sh_matrix','file')~=0 && ...
    exist('fibonacci_sphere','file')~=0, ...
    'Add SOFAload, real_sh_matrix, and fibonacci_sphere to MATLAB path.');

%% Load trained checkpoints, subject splits and fixed PCA bases
nRuns = numel(cfg.Mlist);
runs = cell(1,nRuns);
for a = 1:nRuns
    M = cfg.Mlist(a);
    file = fullfile(cfg.rootDir,'results','vmf_fixed_frequency', ...
        sprintf('fixed_pca_%g_%g_M%d_fold%d_ear%d.mat', ...
        cfg.rangeHz(1),cfg.rangeHz(2),M,cfg.fold,cfg.ear));
    assert(isfile(file),'Missing M%d checkpoint: %s',M,file);
    T = load(file,'report');
    assert(isfield(T,'report') && isfield(T.report,'encoder'), ...
        'Invalid checkpoint: %s',file);
    R = T.report; c = R.cfg;
    assert(c.fold==cfg.fold && c.ear==cfg.ear && c.M==M && c.K==10 && ...
        c.rank==32 && isequal(double(c.rangeHz(:)),double(cfg.rangeHz(:))), ...
        'M%d checkpoint settings do not match.',M);
    if a>1
        R0 = runs{1}.R;
        assert(isequal(double(R.valIdx(:)),double(R0.valIdx(:))) && ...
            isequal(double(R.trainIdx(:)),double(R0.trainIdx(:))) && ...
            isequal(double(R.testIdx(:)),double(R0.testIdx(:))) && ...
            strcmp(char(R.pcaFile),char(R0.pcaFile)) && ...
            strcmp(char(c.vmfFile),char(R0.cfg.vmfFile)), ...
            'M32/M128 checkpoints must share fold, split, R32 PCA and vMF data.');
    end
    runs{a} = struct('R',R,'c',c,'file',file);
end

R0 = runs{1}.R;
c0 = runs{1}.c;
P32 = load(R0.pcaFile,'basis','meanVec','meta');
D = load(c0.vmfFile,'allModels','subjectIDs','frequencies','freqBins','dirs');
tr = double(R0.trainIdx(:));
va = double(R0.valIdx(:)); % Never use testIdx for evaluation/weighting.
subjectIDs = double(D.subjectIDs(:));
N = numel(va);
assert(strcmp(char(P32.meta.targetMode),'magnitude_linear_nmse') && ...
    P32.meta.latentDim==32 && ...
    isequal(double(P32.meta.subjectIDs(:)),subjectIDs) && ...
    isequal(double(P32.meta.trainIdx(:)),tr) && ...
    isequal(double(P32.meta.valIdx(:)),va) && ...
    numel(tr)==70 && N==10 && isempty(intersect(tr,va)), ...
    'PCA/checkpoint subject split mismatch.');
assert(isfield(D,'dirs') && size(D.dirs,2)==3, ...
    'Original vMF fitting directions D.dirs are required.');
assert(isequal(size(P32.basis),[64*2049 32]), ...
    'Invalid R32 basis dimensions.');
[dirs64,az64,el64] = fibonacci_sphere(64);
assert(max(abs(double(P32.meta.dirs64(:))-double(dirs64(:))))<1e-10, ...
    'PCA basis and 64-direction output grid disagree.');
Y64 = real_sh_matrix(16,az64,el64);

for a=1:nRuns
    R = runs{a}.R; c = runs{a}.c;
    vmfIdx = double(R.selection.vmfIdx(:));
    fftBins = double(R.selection.fftBins(:));
    freqHz = double(R.selection.freqHz(:));
    srcHz = double(D.frequencies(:));
    pcaHz = double(P32.meta.freqHz(:));
    assert(numel(vmfIdx)==c.M && numel(fftBins)==c.M && ...
        numel(freqHz)==c.M && numel(unique(fftBins))==c.M && ...
        all(vmfIdx>=1 & vmfIdx<=numel(srcHz)) && ...
        all(fftBins>=2 & fftBins<=2049) && ...
        all(vmfIdx==round(vmfIdx)) && all(fftBins==round(fftBins)) && ...
        max(abs(srcHz(vmfIdx)-freqHz))<0.05 && ...
        max(abs(pcaHz(fftBins)-freqHz))<0.05, ...
        'M%d frequency alignment failed.',c.M);
    if isfield(D,'freqBins') && ~isempty(D.freqBins)
        sourceBins = double(D.freqBins(:));
        assert(numel(sourceBins)==numel(srcHz),'vMF freqBins size mismatch.');
        if any(sourceBins(vmfIdx)~=fftBins)
            warning('M%d: vMF freqBins metadata differ; matching Hz was verified.',c.M);
        end
    end
    runs{a}.vmfIdx = vmfIdx;
    runs{a}.fftBins = fftBins;
    runs{a}.freqHz = freqHz;
    runs{a}.idxObs = reshape(bsxfun(@plus,(fftBins.'-1)*64,(1:64).'),[],1);
    fprintf('Checkpoint M%d: %s\n',c.M,runs{a}.file);
end

% R64 must already exist, from hrtf_pca_linear_nmse_basis.m with rank=64.
% This script does not secretly retrain/recompute that PCA basis.
p64File = fullfile(cfg.rootDir,'results', ...
    'magnitude_linear_nmse_pca_basis_R64', ...
    sprintf('fold_%d_ear_%d.mat',cfg.fold,cfg.ear));
hasR64 = isfile(p64File);
if hasR64
    P64 = load(p64File,'basis','meanVec','meta');
    m = P64.meta; m32 = P32.meta;
    assert(strcmp(char(m.targetMode),'magnitude_linear_nmse') && ...
        m.latentDim==64 && m.fold==cfg.fold && m.ear==cfg.ear && ...
        isequal(size(P64.basis),[64*2049 64]) && ...
        isequal(double(m.trainIdx(:)),tr) && ...
        isequal(double(m.valIdx(:)),va) && ...
        isequal(double(m.testIdx(:)),double(m32.testIdx(:))) && ...
        isequal(double(m.subjectIDs(:)),subjectIDs) && ...
        max(abs(double(m.dirs64(:))-double(m32.dirs64(:))))<1e-10 && ...
        max(abs(double(m.freqHz(:))-double(m32.freqHz(:))))<0.05 && ...
        abs(double(m.dbFloor)-double(m32.dbFloor))<1e-12, ...
        'R64 basis is incompatible with R32 dataset, fold or split.');
    B64 = double(P64.basis); mu64 = double(P64.meanVec(:));
    fprintf('R64 basis available: %s\n',p64File);
else
    fprintf(['\nR64 basis NOT FOUND -> only the R64 variant will be SKIPPED.\n', ...
        'Build it separately with hrtf_pca_linear_nmse_basis.m:\n', ...
        '  cfg.rank=64; cfg.ears=%d; cfg.foldsToBuild=%d.\n\n'], ...
        cfg.ear,cfg.fold);
end

% Build GT only for validation subjects; no test data loaded.
fprintf('\nLoading %d validation HRTFs...\n',N);
GT = double(loadTargets(c0.dataDir,D.subjectIDs,va,cfg.ear,Y64, ...
    c0.dbFloor,P32.meta.fs));
B32 = double(P32.basis);
mu32 = double(P32.meanVec(:));
nmse = @(p,y) 100*sum((p-y).^2,1)./max(sum(y.^2,1),eps);
oracle32 = mean(nmse(mu32+B32*(B32'*(GT-mu32)),GT));
if hasR64
    oracle64 = mean(nmse(mu64+B64*(B64'*(GT-mu64)),GT));
else
    oracle64 = NaN;
end
fprintf('PCA Oracle: R32 %.3f%% | R64 %.3f%%\n',oracle32,oracle64);

% Frequency weights: measured only on 70 TRAIN subjects
% Fit quality per selected frequency:
% err(f) = mean_train ||VMF(f)-GT(f)||^2 / ||GT(f)||^2.
% w(f) is inverse error, capped and normalized (mean weight=1).
allBins = []; allVmfIdx = [];
for a=1:nRuns
    allBins = [allBins; runs{a}.fftBins]; %#ok<AGROW>
    allVmfIdx = [allVmfIdx; runs{a}.vmfIdx]; %#ok<AGROW>
end
[unionBins,keep] = unique(allBins,'stable');
unionVmfIdx = allVmfIdx(keep);
for a=1:nRuns
    [found,pos] = ismember(runs{a}.fftBins,unionBins);
    assert(all(found) && isequal(unionVmfIdx(pos),runs{a}.vmfIdx), ...
        'The two frequency selections disagree on vMF indices.');
    runs{a}.unionPos = pos;
end
fprintf('\nEstimating vMF fitting reliability on %d TRAIN subjects (%d unique bands)...\n', ...
    numel(tr),numel(unionBins));
trainErr = trainVmfErrors(D,tr,cfg.ear,unionVmfIdx,unionBins, ...
    double(D.dirs),double(dirs64),Y64,c0.dataDir, ...
    c0.dbFloor,P32.meta.fs);
assert(all(isfinite(trainErr)) && all(trainErr>=0), ...
    'Invalid training-only frequency errors.');

% Compare the variants on exactly the same validation subjects
methods = {'Neural R32','vMF-only R32','Correction R32', ...
    'Weighted R32','Correction R64'};
nMethods = numel(methods);
allScores = cell(nRuns,nMethods);
allObs = cell(nRuns,nMethods);
allUnobs = cell(nRuns,nMethods);
allBest = nan(nRuns,nMethods);
allLambda = nan(nRuns,nMethods);
allBase = nan(1,nRuns);

for a=1:nRuns
    R = runs{a}.R; c = runs{a}.c; M = c.M;
    obsIdx = runs{a}.idxObs;
    mask = true(64*2049,1);
    mask(obsIdx) = false;
    otherIdx = find(mask);
    BS = B32(obsIdx,:);
    muS = mu32(obsIdx);
    GTobs = GT(obsIdx,:);
    [X,U] = collectInputs(D,va,c.ear,runs{a}.vmfIdx,c.K);
    X(5,:,:,:) = single((double(X(5,:,:,:))-R.kappaMean)/R.kappaStd);
    U = bsxfun(@rdivide,bsxfun(@minus,U,R.scaleMean),R.scaleStd);
    enc = restoreParams(R.encoder);
    zNN = double(R.zScale)*double(extractdata(forwardEncoder(enc,X,U,c)));
    assert(isequal(size(zNN),[32 N]),'Unexpected M%d encoder output.',M);
    Pred = mu32+B32*zNN;
    baseFull = nmse(Pred,GT);
    assert(abs(mean(baseFull)/100-double(R.validation.fixedPCA))<2e-3, ...
        'M%d original checkpoint validation NMSE cannot be reproduced.',M);
    allBase(a) = mean(baseFull);

    VMFobs = zeros(64*M,N);
    for i=1:N
        for m=1:M
            vm = D.allModels{va(i),runs{a}.vmfIdx(m),c.ear};
            assert(~isempty(vm) && numel(vm.pi)==c.K, ...
                'Missing vMF observation for validation subject pp%d.',subjectIDs(va(i)));
            block = (m-1)*64+(1:64);
            VMFobs(block,i) = vmfMagnitude64(vm,double(D.dirs),double(dirs64));
        end
    end

    % Reliability weights from TRAIN only; 0.25..4 relative scale.
    rawErr = trainErr(runs{a}.unionPos);
    rawWeights = 1./max(rawErr,1e-4);
    rawWeights = rawWeights/mean(rawWeights);
    w = min(max(rawWeights,cfg.weightBounds(1)),cfg.weightBounds(2));
    w = w/mean(w);
    wRows = repelem(w(:),64);

    fprintf('\n======== M%d | %g-%g Hz ========\n',M,c.rangeHz);
    fprintf('Original full NMSE: %.3f%% | vMF observed NMSE: %.3f%%\n', ...
        mean(baseFull),mean(nmse(VMFobs,GTobs)));
    fprintf('Train reliability weights: min %.3f, max %.3f\n',min(w),max(w));
    G = BS'*BS;
    scaleG = trace(G)/32;
    assert(isfinite(scaleG) && scaleG>0,'Invalid R32 Gram scaling.');
    Gw = BS'*(BS.*wRows);
    scaleGw = trace(Gw)/32;
    assert(isfinite(scaleGw) && scaleGw>0,'Invalid weighted Gram scaling.');
    Q = BS'*(VMFobs-Pred(obsIdx,:));
    Qonly = BS'*(VMFobs-muS);
    Qw = BS'*((VMFobs-Pred(obsIdx,:)).*wRows);

    if hasR64
        BS64 = B64(obsIdx,:);
        z64prior = B64'*(Pred-mu64); % Map R32 NN prediction to R64 basis.
        z64prior(33:end,:) = 0;     % Do NOT invent higher-mode NN predictions.
        Pred64prior = mu64+B64*z64prior;
        G64 = BS64'*BS64;
        scaleG64 = trace(G64)/64;
        assert(isfinite(scaleG64) && scaleG64>0,'Invalid R64 Gram scaling.');
        penalty = diag([ones(32,1);cfg.r64ExtraPenalty*ones(32,1)]);
        Q64 = BS64'*(VMFobs-Pred64prior(obsIdx,:));
    end

    for k=1:nMethods
        if k==5 && ~hasR64, continue; end
        scores = zeros(numel(cfg.lambdas),N);
        obsScores = scores;
        otherScores = scores;
        for l=1:numel(cfg.lambdas)
            lam = cfg.lambdas(l);
            switch k
                case 1 % Neural prediction, λ independent.
                    Yhat = Pred;
                case 2 % vMF only; 0-coefficient prior = train PCA mean.
                    alpha = lam/scaleG;
                    z = (eye(32)+alpha*G)\(alpha*Qonly);
                    Yhat = mu32+B32*z;
                case 3 % Original NN + vMF correction.
                    alpha = lam/scaleG;
                    dz = (eye(32)+alpha*G)\(alpha*Q);
                    Yhat = Pred+B32*dz;
                case 4 % Training-error-weighted vMF correction.
                    alpha = lam/scaleGw;
                    dz = (eye(32)+alpha*Gw)\(alpha*Qw);
                    Yhat = Pred+B32*dz;
                case 5 % R64, with strong penalty on modes 33..64.
                    alpha = lam/scaleG64;
                    dz = (penalty+alpha*G64)\(alpha*Q64);
                    Yhat = Pred64prior+B64*dz;
            end
            scores(l,:) = nmse(Yhat,GT);
            obsScores(l,:) = nmse(Yhat(obsIdx,:),GTobs);
            otherScores(l,:) = nmse(Yhat(otherIdx,:),GT(otherIdx,:));
        end
        [best,bestIdx] = min(mean(scores,2));
        allScores{a,k} = scores;
        allObs{a,k} = obsScores;
        allUnobs{a,k} = otherScores;
        allBest(a,k) = best;
        allLambda(a,k) = cfg.lambdas(bestIdx);
    end
end

% Report all four correction strategies and compare M32/M128
fprintf('\n\n================= VALIDATION COMPARISON =================\n');
fprintf('Fold %d, ear %d, %d validation subjects | all full NMSE in %%\n', ...
    cfg.fold,cfg.ear,N);
fprintf('R32 oracle %.3f%% | R64 oracle %.3f%% (NaN if missing)\n', ...
    oracle32,oracle64);
fprintf('%-6s %-19s %9s %10s %10s %10s %11s\n', ...
    'M','Method','best lam','FULL %','OBS %','UNOBS %','Gain vs NN');
for a=1:nRuns
    for k=1:nMethods
        if isempty(allScores{a,k}), continue; end
        l = find(cfg.lambdas==allLambda(a,k),1);
        fprintf('%-6d %-19s %9.3g %10.3f %10.3f %10.3f %+11.3f\n', ...
            cfg.Mlist(a),methods{k},allLambda(a,k), ...
            mean(allScores{a,k}(l,:)),mean(allObs{a,k}(l,:)), ...
            mean(allUnobs{a,k}(l,:)),allBest(a,k)-allBase(a));
    end
end
fprintf('\nAt FIXED lambda=10 (no per-variant lambda tuning):\n');
fixedIndex = find(cfg.lambdas==10,1);
for a=1:nRuns
    fprintf('M%-3d | NN %.3f%% | vMF-only %.3f%% | R32 %.3f%% | Weighted %.3f%%', ...
        cfg.Mlist(a),allBest(a,1), ...
        mean(allScores{a,2}(fixedIndex,:)), ...
        mean(allScores{a,3}(fixedIndex,:)), ...
        mean(allScores{a,4}(fixedIndex,:)));
    if hasR64
        fprintf(' | R64 %.3f%%',mean(allScores{a,5}(fixedIndex,:)));
    end
    fprintf('\n');
end
fprintf('\nAll models use the same %d validation subjects. TEST untouched.\n',N);
fprintf('Best lambdas are VALIDATION-selected, not independent test results.\n');
fprintf('No neural training, PCA fitting, or output files.\n');

%% Visualization (optional: one compact figure)
if cfg.makePlot
    figure('Color','w','Name','vMF PCA correction: M32 vs M128');
    tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
    for a=1:nRuns
        nexttile;
        valid = find(~isnan(allBest(a,:)));
        vals = allBest(a,valid);
        bar(vals);
        xticks(1:numel(valid));
        xticklabels(methods(valid));
        xtickangle(35);
        ylabel('Validation full-band NMSE (%)');
        title(sprintf('M%d | PCA R32 oracle %.3f%%',cfg.Mlist(a),oracle32));
        yline(oracle32,'--','R32 Oracle');
        if hasR64, yline(oracle64,':','R64 Oracle'); end
        grid on;
    end
end

%% Functions
function [X,U] = collectInputs(D,ids,ear,bins,K)
    M = numel(bins); N = numel(ids);
    X = zeros(5,K,M,N,'single'); U = zeros(1,M,N,'single');
    for i=1:N
        for m=1:M
            vm = D.allModels{ids(i),bins(m),ear};
            assert(~isempty(vm),'Missing vMF mixture.');
            p = double(vm.pi(:));
            centers = double(vm.mu);
            kap = double(vm.kappa(:));
            scale = double(vm.scale);
            assert(numel(p)==K && isequal(size(centers),[K 3]) && ...
                numel(kap)==K && all(isfinite([p;centers(:);kap;scale])) && ...
                all(p>=0) && all(kap>=0) && scale>=0 && abs(sum(p)-1)<1e-2, ...
                'Invalid vMF parameters.');
            X(:,:,m,i) = single([p.';centers.';log1p(kap).']);
            U(1,m,i) = single(log1p(scale));
        end
    end
end

function y = vmfMagnitude64(vm,fitDirs,dirs64)
    % Scale normalization must use ORIGINAL vMF fitting directions.
    p = double(vm.pi(:).');
    kap = double(vm.kappa(:).');
    centers = double(vm.mu);
    K = numel(kap);
    assert(isequal(size(centers),[K 3]) && all(p>=0) && ...
        all(kap>=0) && isfinite(double(vm.scale)),'Invalid mixture.');
    logC = -log(4*pi)*ones(1,K);
    ix = kap>=1e-8;
    logSinh = kap(ix)-log(2)+log1p(-exp(-2*kap(ix)));
    logC(ix) = log(kap(ix))-log(4*pi)-logSinh;
    v = log(max(p,realmin)) + logC;
    Vfit = exp(bsxfun(@plus,(fitDirs*centers.').*kap,v));
    Vout = exp(bsxfun(@plus,(dirs64*centers.').*kap,v));
    normalizer = sum(Vfit(:));
    assert(isfinite(normalizer) && normalizer>0,'Invalid vMF normalizer.');
    y = double(vm.scale)*sum(Vout,2)/normalizer;
    assert(all(isfinite(y(:))) && all(y(:)>=0),'Invalid vMF reconstruction.');
end

function err = trainVmfErrors(D,tr,ear,vmfIdx,fftBins,fitDirs,dirs64, ...
        Y64,dataDir,dbFloor,fs)
    nF = numel(vmfIdx);
    err = zeros(nF,1);
    prevPos = [];
    Ym = [];
    for i=1:numel(tr)
        sid = double(D.subjectIDs(tr(i)));
        file = fullfile(dataDir,sprintf('pp%d_HRIRs_measured.sofa',sid));
        if ~isfile(file)
            file = fullfile(dataDir,sprintf('pp%03d_HRIRs_measured.sofa',sid));
        end
        assert(isfile(file),'Missing training SOFA pp%d.',sid);
        sofa = SOFAload(file);
        assert(abs(double(sofa.Data.SamplingRate)-double(fs))<1e-3, ...
            'Sampling rate mismatch at pp%d.',sid);
        pos = double(sofa.SourcePosition(:,1:2));
        if ~isequal(pos,prevPos)
            Ym = real_sh_matrix(16,deg2rad(pos(:,1)),deg2rad(pos(:,2)));
            prevPos = pos;
        end
        ir = squeeze(sofa.Data.IR(:,ear,:));
        H = fft(double(ir),4096,2);
        coef = Ym\H(:,fftBins);
        target = max(abs(Y64*coef),dbFloor);  % [64 x selected bands]
        for f=1:nF
            vm = D.allModels{tr(i),vmfIdx(f),ear};
            assert(~isempty(vm),'Missing training vMF pp%d.',sid);
            y = vmfMagnitude64(vm,fitDirs,dirs64);
            truth = target(:,f);
            err(f) = err(f)+sum((y-truth).^2)/max(sum(truth.^2),eps);
        end
        if mod(i,20)==0 || i==numel(tr)
            fprintf('  TRAIN reliability: %d / %d subjects\n',i,numel(tr));
        end
    end
    err = err/numel(tr);
end

function p = restoreParams(p)
    if isstruct(p)
        f = fieldnames(p);
        for j=1:numel(f),p.(f{j})=restoreParams(p.(f{j}));end
    else
        p = dlarray(single(p));
    end
end

function y = mlp(p,x)
    y = p.W2*relu(p.W1*x+p.b1)+p.b2;
end

function z = forwardEncoder(enc,X,U,c)
    K = c.K; M = c.M; N = size(X,4);
    comp = mlp(enc.comp,dlarray(reshape(X,[5 K*M*N])));
    comp = reshape(comp,[c.compDim K M*N]);
    weights = dlarray(reshape(X(1,:,:,:),[1 K M*N]));
    pooled = reshape(sum(comp.*weights,2),[c.compDim M N]);
    features = cat(1,pooled,dlarray(single(U)));
    z = mlp(enc.head,reshape(features,[(c.compDim+1)*M N]));
end

function A = loadTargets(dataDir,subjectIDs,ids,ear,Y64,floorMag,fs)
    A = zeros(64*2049,numel(ids),'single');
    oldPositions = [];
    Ym = [];
    for i=1:numel(ids)
        sid = double(subjectIDs(ids(i)));
        file = fullfile(dataDir,sprintf('pp%d_HRIRs_measured.sofa',sid));
        if ~isfile(file)
            file = fullfile(dataDir,sprintf('pp%03d_HRIRs_measured.sofa',sid));
        end
        assert(isfile(file),'Missing SOFA pp%d.',sid);
        sofa = SOFAload(file);
        assert(abs(double(sofa.Data.SamplingRate)-double(fs))<1e-3, ...
            'Sampling rate mismatch at pp%d.',sid);
        positions = double(sofa.SourcePosition(:,1:2));
        if ~isequal(positions,oldPositions)
            Ym = real_sh_matrix(16,deg2rad(positions(:,1)),deg2rad(positions(:,2)));
            oldPositions = positions;
        end
        ir = squeeze(sofa.Data.IR(:,ear,:));
        H = fft(double(ir),4096,2);
        sh = Ym\H(:,1:2049);
        mag = max(abs(Y64*sh),floorMag);
        assert(isequal(size(mag),[64 2049]) && all(isfinite(mag(:))));
        A(:,i) = single(mag(:));
    end
end
