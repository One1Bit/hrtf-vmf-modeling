% vMF-aware PCA correction on VALIDATION subjects only.
% No retraining, no PCA fitting, no checkpoint modifications, no files saved.
% Uses the exact vmf_fixed_pca.m encoder, PCA target and vMF normalization.
%
% Objective: ||z - zNN||^2 + alpha * ||muS + BS*z - yVMF||^2
% alpha = lambda / mean(diag(BS'*BS)), for comparable lambda across M.
% lambda=0 exactly reproduces the saved Fixed PCA prediction.

clear; clc;

cfg.rootDir = '/Users/one/Study/HRTF modeling /Matlab and datasets/hrtf-vmf-modeling';
cfg.fold = 1;
cfg.ear = 1;
cfg.rangeHz = [200 18000];  % [2000 10000] or [200 18000]
cfg.M = 32;                  % 32, 64, 128, 256
cfg.lambdas = [0 0.01 0.03 0.1 0.3 1 3 10 30 100];
cfg.exampleSubjectID = 3;    % If not in validation, use first validation subject
cfg.exampleDirectionDeg = [0 0];
cfg.makePlot = true;

checkpoint = fullfile(cfg.rootDir,'results','vmf_fixed_frequency', ...
    sprintf('fixed_pca_%g_%g_M%d_fold%d_ear%d.mat', ...
    cfg.rangeHz(1),cfg.rangeHz(2),cfg.M,cfg.fold,cfg.ear));
assert(isfile(checkpoint),'Missing checkpoint: %s',checkpoint);
assert(exist('SOFAload','file')~=0 && exist('real_sh_matrix','file')~=0 && ...
       exist('fibonacci_sphere','file')~=0, ...
       'Add SOFAload, real_sh_matrix, and fibonacci_sphere to MATLAB path.');
T = load(checkpoint,'report');
assert(isfield(T,'report'),'Checkpoint is missing report.');
R = T.report; c = R.cfg;
assert(c.fold==cfg.fold && c.ear==cfg.ear && c.M==cfg.M && ...
    isequal(double(c.rangeHz(:)),double(cfg.rangeHz(:))), ...
    'Checkpoint settings differ from requested configuration.');
P = load(R.pcaFile,'basis','meanVec','meta');
D = load(c.vmfFile,'allModels','subjectIDs','frequencies','freqBins','dirs');
assert(isfield(D,'dirs') && size(D.dirs,2)==3, ...
    'vMF fitting direction grid D.dirs is missing.');
assert(strcmp(char(P.meta.targetMode),'magnitude_linear_nmse'), ...
    'Expected the LINEAR-magnitude PCA basis.');
assert(isequal(double(D.subjectIDs(:)),double(P.meta.subjectIDs(:))) && ...
    isequal(double(R.valIdx(:)),double(P.meta.valIdx(:))), ...
    'Checkpoint, vMF and PCA subject metadata mismatch.');
assert(all(isfinite(cfg.lambdas)) && all(cfg.lambdas>=0) && ...
    any(cfg.lambdas==0),'cfg.lambdas must include zero and be nonnegative.');

ids = double(R.valIdx(:));  % VALIDATION ONLY. TEST is never opened.
N = numel(ids);
subjectIDs = double(D.subjectIDs(ids));
% Force every index and frequency array to a COLUMN vector. Without (:),
% a row-vs-column comparison creates an M-by-M logical matrix in MATLAB.
vmfIdx = double(R.selection.vmfIdx(:));
fftBins = double(R.selection.fftBins(:));
freqHz = double(R.selection.freqHz(:));
pcaHz = double(P.meta.freqHz(:));
vmfHz = double(D.frequencies(:));
assert(numel(vmfIdx)==c.M && numel(fftBins)==c.M && ...
    numel(unique(fftBins))==c.M && ...
    all(fftBins>=2 & fftBins<=2049) && ...
    all(vmfIdx>=1 & vmfIdx<=numel(vmfHz)) && ...
    all(vmfIdx==round(vmfIdx)) && all(fftBins==round(fftBins)) && ...
    max(abs(pcaHz(fftBins)-freqHz))<0.05 && ...
    max(abs(vmfHz(vmfIdx)-freqHz))<0.05, ...
    'Selected vMF and FFT frequency indices disagree.');
if isfield(D,'freqBins') && ~isempty(D.freqBins)
    sourceBins = double(D.freqBins(:));
    assert(numel(sourceBins)==numel(vmfHz), ...
        'Source vMF freqBins length disagrees with vMF frequencies.');
    if any(sourceBins(vmfIdx)~=fftBins)
        warning('vMF freqBins metadata differ from selected FFT bins; frequencies matched by Hz.');
    end
end

[dirs64,az64,el64] = fibonacci_sphere(64);
assert(max(abs(double(P.meta.dirs64(:))-double(dirs64(:))))<1e-10, ...
    'Spatial directions disagree with PCA basis.');
Y64 = real_sh_matrix(16,az64,el64);
B = double(P.basis);
mu = double(P.meanVec(:));
rankPCA = size(B,2);
assert(isequal(size(B),[64*2049 c.rank]) && ...
    numel(mu)==64*2049,'Invalid PCA basis dimensions.');

% Reproduce encoder inputs and its exact saved normalization.
[X,U] = collectInputs(D,ids,c.ear,vmfIdx,c.K);
X(5,:,:,:) = single((double(X(5,:,:,:))-R.kappaMean)/R.kappaStd);
U = bsxfun(@rdivide,bsxfun(@minus,U,R.scaleMean),R.scaleStd);
encoder = restoreParams(R.encoder);
zNN = double(R.zScale)*double(extractdata(forwardEncoder(encoder,X,U,c)));
assert(isequal(size(zNN),[rankPCA N]),'Unexpected encoder output shape.');

% Same GT as training: SOFA -> complex SH -> absolute magnitude, linear.
GT = double(loadTargets(c.dataDir,D.subjectIDs,ids,c.ear, ...
    Y64,c.dbFloor,P.meta.fs));
Pred = mu + B*zNN;
Oracle = mu + B*(B'*(GT-mu));

% Rows for the M observed FFT bins, each containing all 64 directions.
idxObs = reshape(bsxfun(@plus,(fftBins(:).'-1)*64,(1:64).'),[],1);
idxOther = true(size(mu));
idxOther(idxObs) = false;
idxOther = find(idxOther);
BS = B(idxObs,:);
muS = mu(idxObs);
GTobs = GT(idxObs,:);
PredObs = Pred(idxObs,:);
VMFobs = zeros(64*c.M,N);
for i=1:N
    for m=1:c.M
        vm = D.allModels{ids(i),vmfIdx(m),c.ear};
        assert(~isempty(vm) && numel(vm.pi)==c.K, ...
            'Missing K=10 vMF for pp%d at %.1f Hz',subjectIDs(i),freqHz(m));
        block = (m-1)*64+(1:64);
        VMFobs(block,i) = vmfMagnitude64(vm,double(D.dirs),double(dirs64));
    end
end

% Subject-wise NMSE (%) -- the exact convention used by the checkpoint.
nmse = @(p,y) 100*sum((p-y).^2,1)./max(sum(y.^2,1),eps);
baseFull = nmse(Pred,GT);
baseObs = nmse(PredObs,GTobs);
baseOther = nmse(Pred(idxOther,:),GT(idxOther,:));
vmfObs = nmse(VMFobs,GTobs);
oracleFull = nmse(Oracle,GT);

% Solve a 32x32 linear system for each lambda; no iterative fitting.
G = BS'*BS;
scaleG = trace(G)/rankPCA;
assert(isfinite(scaleG) && scaleG>0,'Invalid selected PCA Gram matrix.');
residual = VMFobs - PredObs;
Q = BS'*residual;
I = eye(rankPCA);
L = numel(cfg.lambdas);
fullScores = zeros(L,N);
obsScores = zeros(L,N);
otherScores = zeros(L,N);
for l=1:L
    alpha = cfg.lambdas(l)/scaleG;
    delta = (I+alpha*G)\(alpha*Q);  % [rank x subjects]
    corrected = Pred+B*delta;
    fullScores(l,:) = nmse(corrected,GT);
    obsScores(l,:) = nmse(corrected(idxObs,:),GTobs);
    otherScores(l,:) = nmse(corrected(idxOther,:),GT(idxOther,:));
end

% Lambda is chosen on VALIDATION: exploratory only, NOT an unbiased test score.
[~,bestIdx] = min(mean(fullScores,2));
bestLambda = cfg.lambdas(bestIdx);
alphaBest = bestLambda/scaleG;
deltaBest = (I+alphaBest*G)\(alphaBest*Q);
Best = Pred+B*deltaBest;

% Diagnostic ceiling for the same selected lambda: replace approximate
% vMF constraints by exact observed GT (not available at inference).
deltaIdeal = (I+alphaBest*G)\(alphaBest*(BS'*(GTobs-PredObs)));
Ideal = Pred+B*deltaIdeal;
idealFull = nmse(Ideal,GT);

% Verify baseline score against the original checkpoint's stored validation.
assert(abs(mean(baseFull)/100-double(R.validation.fixedPCA))<2e-3, ...
    'Baseline mismatch with saved checkpoint: check target/encoder pipeline.');

fprintf('\nCheckpoint: %s\n',checkpoint);
fprintf('Fold %d | ear %d | range %g-%g Hz | M=%d | %d validation subjects\n', ...
    c.fold,c.ear,c.rangeHz,c.M,N);
fprintf('Observed vMF NMSE: %.3f%% | Baseline observed NMSE: %.3f%%\n', ...
    mean(vmfObs),mean(baseObs));
fprintf('PCA Oracle FULL NMSE: %.3f%%\n',mean(oracleFull));
fprintf('\n%-10s %12s %12s %12s\n','lambda','FULL %','OBS %','UNOBS %');
for l=1:L
    fprintf('%-10.4g %11.3f%% %11.3f%% %11.3f%%\n', ...
        cfg.lambdas(l),mean(fullScores(l,:)), ...
        mean(obsScores(l,:)),mean(otherScores(l,:)));
end
fprintf('\nBEST validation lambda: %g\n',bestLambda);
fprintf('Full NMSE: %.3f%% -> %.3f%% (change %+0.3f percentage points)\n', ...
    mean(baseFull),mean(fullScores(bestIdx,:)), ...
    mean(fullScores(bestIdx,:))-mean(baseFull));
fprintf('Improved subjects: %d / %d\n', ...
    nnz(fullScores(bestIdx,:)<baseFull),N);
fprintf('GT-observation correction at same lambda (diagnostic ONLY): %.3f%% full NMSE\n', ...
    mean(idealFull));
fprintf('\n%-9s %12s %12s %12s %12s\n', ...
    'Subject','VMF obs','PCA full','Corrected','Change pp');
for i=1:N
    fprintf('pp%-7d %11.3f%% %11.3f%% %11.3f%% %+11.3f\n', ...
        subjectIDs(i),vmfObs(i),baseFull(i), ...
        fullScores(bestIdx,i),fullScores(bestIdx,i)-baseFull(i));
end
fprintf('\nNo training. No files written. TEST set untouched.\n');
fprintf('NOTE: selected lambda and its score are VALIDATION results, not independent test.\n');

%% Visualization
if cfg.makePlot
    i = find(subjectIDs==cfg.exampleSubjectID,1);
    if isempty(i)
        i = 1;
        fprintf('pp%d is not in validation; plotting pp%d instead.\n', ...
            cfg.exampleSubjectID,subjectIDs(i));
    end
    az = deg2rad(cfg.exampleDirectionDeg(1));
    el = deg2rad(cfg.exampleDirectionDeg(2));
    direction = [cos(el)*cos(az),cos(el)*sin(az),sin(el)];
    [~,d] = max(double(dirs64)*direction.');
    fAll = double(P.meta.freqHz(:));
    toDB = @(v) 20*log10(max(v,c.dbFloor));
    Hgt = reshape(GT(:,i),64,2049);
    Hbase = reshape(Pred(:,i),64,2049);
    Hnew = reshape(Best(:,i),64,2049);
    Horacle = reshape(Oracle(:,i),64,2049);
    V = reshape(VMFobs(:,i),64,c.M);
    plotIdx = 1:ceil(c.M/64):c.M;  % limit marker clutter when M=128/256

    figure('Color','w','Name','vMF-aware PCA correction');
    tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
    nexttile; hold on;
    plot(fAll,toDB(Hgt(d,:)),'k','LineWidth',1.25,'DisplayName','GT');
    plot(fAll,toDB(Hbase(d,:)),'Color',[0.62 0.23 0.72], ...
        'LineWidth',1.1,'DisplayName','Fixed PCA');
    plot(fAll,toDB(Hnew(d,:)),'Color',[0.12 0.54 0.75], ...
        'LineWidth',1.1,'DisplayName','Corrected PCA');
    plot(fAll,toDB(Horacle(d,:)),'Color',[0.25 0.58 0.35], ...
        'LineWidth',0.9,'DisplayName','PCA Oracle');
    scatter(freqHz(plotIdx),toDB(V(d,plotIdx)),16,'filled', ...
        'MarkerFaceColor',[0.85 0.46 0.12], ...
        'DisplayName','vMF at observed bins');
    grid on; xlim([200 18000]);
    xlabel('Frequency (Hz)'); ylabel('Magnitude (dB)');
    title(sprintf('pp%d | az %g, el %g | lambda %g', ...
        subjectIDs(i),cfg.exampleDirectionDeg,bestLambda));
    legend('Location','best');

    nexttile; hold on;
    pos = cfg.lambdas>0;
    semilogx(cfg.lambdas(pos),mean(fullScores(pos,:),2),'-o', ...
        'DisplayName','Full-band NMSE');
    semilogx(cfg.lambdas(pos),mean(otherScores(pos,:),2),'-s', ...
        'DisplayName','Unobserved NMSE');
    yline(mean(baseFull),'--','Baseline full');
    grid on;
    xlabel('lambda (normalized)'); ylabel('Validation NMSE (%)');
    title(sprintf('All %d validation subjects',N));
    legend('Location','best');
end

%% Functions
function [X,U] = collectInputs(D,ids,ear,bins,K)
    M = numel(bins); N = numel(ids);
    X = zeros(5,K,M,N,'single');
    U = zeros(1,M,N,'single');
    for i=1:N
        for m=1:M
            vm = D.allModels{ids(i),bins(m),ear};
            assert(~isempty(vm),'Missing vMF mixture.');
            piWeight = double(vm.pi(:));
            mu = double(vm.mu);
            kappa = double(vm.kappa(:));
            scale = double(vm.scale);
            assert(numel(piWeight)==K && isequal(size(mu),[K 3]) && ...
                numel(kappa)==K && all(isfinite([piWeight;mu(:);kappa;scale])) && ...
                all(piWeight>=0) && all(kappa>=0) && scale>=0 && ...
                abs(sum(piWeight)-1)<1e-2,'Invalid vMF parameters.');
            X(:,:,m,i) = single([piWeight.';mu.';log1p(kappa).']);
            U(1,m,i) = single(log1p(scale));
        end
    end
end

function y = vmfMagnitude64(vm,fitDirs,dirs64)
    % SAME convention as the existing run_vmf_projection64.m:
    % V = pi * C3(kappa) * exp(kappa * dot(dir,mu));
    % H_vMF(d) = scale * sum_k V(d,k) / sum_d_in_fit_grid sum_k V(d,k).
    piWeight = double(vm.pi(:).');
    kap = double(vm.kappa(:).');
    centers = double(vm.mu);
    K = numel(kap);
    assert(isequal(size(centers),[K 3]) && all(piWeight>=0) && ...
        all(kap>=0) && isfinite(double(vm.scale)),'Invalid vMF mixture.');
    logC = -log(4*pi)*ones(1,K);
    j = kap>=1e-8;
    % log(sinh(kappa)) = kappa - log(2) + log(1-exp(-2*kappa)).
    logSinh = kap(j)-log(2)+log1p(-exp(-2*kap(j)));
    logC(j) = log(kap(j))-log(4*pi)-logSinh;
    weights = log(max(piWeight,realmin)) + logC;
    Vfit = exp(bsxfun(@plus,(fitDirs*centers.').*kap,weights));
    V64 = exp(bsxfun(@plus,(dirs64*centers.').*kap,weights));
    normFit = sum(Vfit(:));
    assert(isfinite(normFit) && normFit>0,'Invalid vMF fitting-grid normalization.');
    y = double(vm.scale)*sum(V64,2)/normFit;
    assert(all(isfinite(y)) && all(y>=0),'Invalid vMF magnitude.');
end

function p = restoreParams(p)
    if isstruct(p)
        fields = fieldnames(p);
        for j=1:numel(fields)
            p.(fields{j}) = restoreParams(p.(fields{j}));
        end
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
    piWeight = dlarray(reshape(X(1,:,:,:),[1 K M*N]));
    pooled = reshape(sum(comp.*piWeight,2),[c.compDim M N]);
    bandInput = cat(1,pooled,dlarray(single(U)));
    z = mlp(enc.head,reshape(bandInput,[(c.compDim+1)*M N]));
end

function A = loadTargets(dataDir,subjectIDs,ids,ear,Y64,floorMag,fs)
    A = zeros(64*2049,numel(ids),'single');
    oldPositions = [];
    Ym = [];
    for i=1:numel(ids)
        id = double(subjectIDs(ids(i)));
        file = fullfile(dataDir,sprintf('pp%d_HRIRs_measured.sofa',id));
        if ~isfile(file)
            file = fullfile(dataDir,sprintf('pp%03d_HRIRs_measured.sofa',id));
        end
        assert(isfile(file),'SOFA file is missing for pp%d.',id);
        sofa = SOFAload(file);
        assert(abs(double(sofa.Data.SamplingRate)-double(fs))<1e-3);
        positions = double(sofa.SourcePosition(:,1:2));
        if ~isequal(positions,oldPositions)
            Ym = real_sh_matrix(16,deg2rad(positions(:,1)),deg2rad(positions(:,2)));
            oldPositions = positions;
        end
        hrirs = squeeze(sofa.Data.IR(:,ear,:));
        H = fft(double(hrirs),4096,2);
        sh = Ym\H(:,1:2049);
        mag = max(abs(Y64*sh),floorMag);
        assert(isequal(size(mag),[64 2049]) && all(isfinite(mag(:))));
        A(:,i) = single(mag(:));
    end
end
