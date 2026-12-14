%% HRTF PCA FIXED BASIS: complex SH OR magnitude dB (Step 4.1 preparation)
% One self-contained script. Requires SOFAload, real_sh_matrix,
% fibonacci_sphere on the MATLAB path.
% cfg.targetMode switches between:
%   'complex_sh'   : [real(C(:)); imag(C(:))] (complex SH preserved)
%   'magnitude_db' : 20*log10(max(abs(Y64*C),cfg.dbFloor)) at 64 dirs
% Both use real PCA scores and full-band frequency bins including DC.
% Each fold is fitted on TRAIN subjects only; validation/test are held out.
% Reuses the subject-wise CV split of hrtf_vmf_model_A_only.m (seed 42).
% The basis is FIXED when the vMF encoder is later trained.
%
% Full SH targets are large. Computation is one ear at a time.
% Existing complex PCA results are preserved when switching modes.
% No figures or target caches; one .mat per fold/ear in selected output dir.
% Full-test dB metrics are appended to the corresponding PCA .mat files.

%% 0. SETTINGS AND SUBJECT-LEVEL SPLITS
clear; clc;
cfg.rootDir = '/Users/one/Study/HRTF modeling /Matlab and datasets/hrtf-vmf-modeling';
cfg.dataDir = fullfile(fileparts(cfg.rootDir),'HUTUBS','HRIRs');
cfg.vmfFile = fullfile(cfg.rootDir,'resultsbackups','vmf_fixed_K=10_full.mat');

cfg.targetMode = 'magnitude_db'; % 'magnitude_db' OR 'complex_sh'
cfg.rank = 32;                 % real PCA latent dimension, <= 69 for 70 train
cfg.ears = 1:2;                % 1=left, 2=right
cfg.foldsToBuild = 1:6;        % 1:6 for complete CV
cfg.nFolds = 6;
cfg.nValSubjects = 10;
cfg.seed = 42;                  % same subject-wise splits as Model A
cfg.blockRows = 8192;
cfg.overwrite = false;
cfg.evaluateMagnitude = true;  % all test subjects x 64 dirs x all bins
cfg.dbFloor = 1e-4;            % same dB floor as former Model A/B

% Separate filenames prevent mixing COMPLEX and MAGNITUDE PCA bases.
% R=32 complex uses the already-existing legacy folder name.
assert(any(strcmp(cfg.targetMode,{'magnitude_db','complex_sh'})), ...
    'Choose targetMode = magnitude_db or complex_sh.');
if strcmp(cfg.targetMode,'complex_sh')
    if cfg.rank==32
        folderName = 'complex_sh_pca_basis_v1';
    else
        folderName = sprintf('complex_sh_pca_basis_R%d',cfg.rank);
    end
else
    folderName = sprintf('magnitude_db_pca_basis_R%d',cfg.rank);
end
cfg.outDir = fullfile(cfg.rootDir,'results',folderName);

assert(isfile(cfg.vmfFile), 'vMF file not found: %s',cfg.vmfFile);
assert(isfolder(cfg.dataDir), 'SOFA folder not found: %s',cfg.dataDir);
assert(exist('SOFAload','file')~=0 && exist('real_sh_matrix','file')~=0, ...
    'Add SOFAload and real_sh_matrix to the MATLAB path.');
assert(all(ismember(cfg.ears,[1 2])) && all(ismember(cfg.foldsToBuild,1:cfg.nFolds)));
assert(cfg.dbFloor>0);
assert(exist('fibonacci_sphere','file')~=0, ...
    'Add fibonacci_sphere.m to the MATLAB path.');

V = load(cfg.vmfFile,'subjectIDs','frequencies','freqBins','Nfft','L');
subjectIDs = double(V.subjectIDs(:));
nSubjects = numel(subjectIDs);
assert(numel(unique(subjectIDs))==nSubjects && nSubjects>cfg.nFolds+cfg.nValSubjects);
Nfft = double(V.Nfft); L = double(V.L);
nFreq = Nfft/2+1;
nSH = (L+1)^2;
nComplex = nSH*nFreq;
nDirs = 64;
if strcmp(cfg.targetMode,'complex_sh')
    nFeatures = 2*nComplex;
else
    nFeatures = nDirs*nFreq;
end
[dirs64,az64,el64] = fibonacci_sphere(nDirs);
Y64 = real_sh_matrix(L,az64,el64);
assert(isequal(size(Y64),[nDirs nSH]),'Invalid 64-direction SH matrix.');
assert(Nfft==4096 && L==16 && nFreq==2049 && nSH==289, ...
    'Unexpected FFT or SH convention; inspect the dataset before continuing.');
assert(isequal(double(V.freqBins(:)),(2:nFreq).'), ...
    'Expected vMF positive-frequency bins 2:Nyquist (DC only in target).');
fs = median(double(V.frequencies(:))./(double(V.freqBins(:))-1))*Nfft;
freqHz = ((0:nFreq-1)'*fs/Nfft);
assert(max(abs(freqHz(2:end)-double(V.frequencies(:))))<1e-3, ...
    'vMF frequencies do not agree with the target FFT grid.');

% EXACTLY the original Model-A CV split, assuming identical subjectID order.
rng(cfg.seed,'twister');
perm = randperm(nSubjects);
foldID = zeros(nSubjects,1);
foldID(perm) = mod(0:nSubjects-1,cfg.nFolds)+1;
trainIdx = cell(cfg.nFolds,1);
valIdx = cell(cfg.nFolds,1);
testIdx = cell(cfg.nFolds,1);
for fold = 1:cfg.nFolds
    testIdx{fold} = find(foldID==fold);
    available = find(foldID~=fold);
    rng(cfg.seed+10*fold,'twister');
    available = available(randperm(numel(available)));
    valIdx{fold} = sort(available(1:cfg.nValSubjects));
    trainIdx{fold} = setdiff((1:nSubjects)',[valIdx{fold};testIdx{fold}]);
    assert(isempty(intersect(trainIdx{fold},testIdx{fold})) && ...
           isempty(intersect(trainIdx{fold},valIdx{fold})) && ...
           isempty(intersect(valIdx{fold},testIdx{fold})), ...
        'Subject leakage detected.');
end
if ~isfolder(cfg.outDir), mkdir(cfg.outDir); end
fprintf('Mode=%s | Subjects=%d | SH=%d | FFT bins=%d | output features=%d\n', ...
    cfg.targetMode,nSubjects,nSH,nFreq,nFeatures);

% Pooled sums let us report genuine RMSE over ALL held-out observations.
pooledSq = zeros(2,2); % [full-band PCA, full-band mean baseline]
pooledN = zeros(2,1);  % full-band observations per ear

%% 1. ORIGINAL SOFA -> SELECTED FULL-BAND TARGETS (one ear at a time)
for ear = cfg.ears
    fprintf('\nEAR %d: building %s targets...\n',ear,cfg.targetMode);
    % Single precision, one ear at a time; no SOFA target cache saved.
    X = zeros(nFeatures,nSubjects,'single');
    previousPositions = [];
    Ymeasured = [];
    for s = 1:nSubjects
        id = subjectIDs(s);
        path = fullfile(cfg.dataDir,sprintf('pp%d_HRIRs_measured.sofa',id));
        if ~isfile(path)
            path = fullfile(cfg.dataDir,sprintf('pp%03d_HRIRs_measured.sofa',id));
        end
        assert(isfile(path),'Missing SOFA for subject %d.',id);
        sofa = SOFAload(path);
        assert(abs(double(sofa.Data.SamplingRate)-fs)<1e-3, ...
            'Sampling rate mismatch for subject %d.',id);
        pos = double(sofa.SourcePosition(:,1:2));
        if ~isequal(pos,previousPositions)
            Ymeasured = real_sh_matrix(L,deg2rad(pos(:,1)),deg2rad(pos(:,2)));
            assert(size(Ymeasured,2)==nSH && size(Ymeasured,1)==size(pos,1), ...
                'Invalid SH basis for subject %d.',id);
            previousPositions = pos;
        end
        h = squeeze(sofa.Data.IR(:,ear,:));
        assert(size(h,1)==size(Ymeasured,1), 'HRIR directions mismatch.');
        H = fft(double(h),Nfft,2);
        C = Ymeasured \ H(:,1:nFreq);    % nSH x nFreq, COMPLEX
        assert(all(isfinite(C(:))), 'Nonfinite SH target for subject %d.',id);
        if strcmp(cfg.targetMode,'complex_sh')
            X(1:nComplex,s) = single(real(C(:)));
            X(nComplex+1:end,s) = single(imag(C(:)));
        else
            Mdb = 20*log10(max(abs(Y64*C),cfg.dbFloor)); % 64 x 2049
            X(:,s) = single(Mdb(:));
        end
        clear sofa h H C Mdb
        if mod(s,16)==0 || s==nSubjects
            fprintf('  Targets: %d/%d subjects\n',s,nSubjects);
        end
    end

    % 2. TRAIN-ONLY PCA/SVD AND SAVE FIXED BASIS
    for fold = cfg.foldsToBuild
        outFile = fullfile(cfg.outDir,sprintf('fold_%d_ear_%d.mat',fold,ear));
        tr = trainIdx{fold}; va = valIdx{fold}; te = testIdx{fold};
        if isfile(outFile) && ~cfg.overwrite
            T = load(outFile,'meta');
            assert(isfield(T,'meta') && T.meta.latentDim==cfg.rank && ...
                (~isfield(T.meta,'targetMode') && strcmp(cfg.targetMode,'complex_sh') || ...
                 isfield(T.meta,'targetMode') && strcmp(T.meta.targetMode,cfg.targetMode)) && ...
                T.meta.nFeatures==nFeatures && ...
                (strcmp(cfg.targetMode,'complex_sh') || ...
                  (isfield(T.meta,'dbFloor') && T.meta.dbFloor==cfg.dbFloor && ...
                   isfield(T.meta,'dirs64') && ...
                   isequal(size(T.meta.dirs64),size(dirs64)) && ...
                   max(abs(T.meta.dirs64(:)-dirs64(:)))<1e-10)) && ...
                isequal(T.meta.trainIDs(:),subjectIDs(tr)) && ...
                isequal(T.meta.testIDs(:),subjectIDs(te)) && ...
                isequal(T.meta.valIDs(:),subjectIDs(va)) && ...
                T.meta.ear==ear && T.meta.Nfft==Nfft && T.meta.L==L, ...
                'Existing file settings differ. Choose a new outDir or overwrite=true.');
            fprintf('Fold %d ear %d already saved; skipping.\n',fold,ear);
            continue
        end
        fprintf('Fold %d ear %d: PCA on %d training subjects...\n', ...
            fold,ear,numel(tr));
        tic;
        [basis,meanVec,trainLatent,eigenvalues,explainedPercent,orthError] = ...
            fitTrainPCA(X,tr,cfg.rank,cfg.blockRows);
        fprintf('  Rank=%d | explained variance=%.2f%% | orthogonality error=%.3g\n', ...
            cfg.rank,explainedPercent(cfg.rank),orthError);

        % 3. HELD-OUT ORACLE RECONSTRUCTION (exact PCA projection scores)
        % No neural network. These are best attainable L2 projections for B.
        if strcmp(cfg.targetMode,'complex_sh')
            diagnostics = evaluatePCA(X,te,meanVec,basis,nSH,nFreq,L,freqHz,cfg.dbFloor);
            diagnostics.example.subjectID = subjectIDs(te(1));
            assert(all(diagnostics.testRelativeRMSE <= ...
                       diagnostics.meanBaselineRelativeRMSE+1e-4), ...
                'Complex PCA projection should not exceed mean baseline.');
            fprintf('  Test complex relative L2: PCA %.4f | mean baseline %.4f\n', ...
                mean(diagnostics.testRelativeRMSE), ...
                mean(diagnostics.meanBaselineRelativeRMSE));
        else
            diagnostics = evaluateMagnitudeAll(X,te,subjectIDs,meanVec,basis, ...
                Y64,cfg.dbFloor,cfg.targetMode);
            % dB RMSE is the PRIMARY metric in this branch.
            fprintf('  Test full-band dB RMSE: PCA %.2f | mean baseline %.2f\n', ...
                diagnostics.rmseDb,diagnostics.baselineRmseDb);
        end
        diagnostics.explainedPercent = explainedPercent;
        diagnostics.orthogonalityMaxError = orthError;

        % General reconstruction: xhat = meanVec + basis * latentZ
        %   complex_sh: reshape complex(real(xhat),imag(xhat)) to [289 x 2049]
        %   magnitude_db: reshape xhat to [64 x 2049] directly (already dB)
        meta = struct();
        meta.version = 2;
        meta.targetMode = cfg.targetMode;
        if strcmp(cfg.targetMode,'complex_sh')
            meta.target = 'original SOFA full-band complex SH coefficients';
            meta.encoding = '[real(C(:)); imag(C(:))], C=[nSH x nFreq]';
        else
            meta.target = 'original SOFA full-band HRTF magnitude in dB';
            meta.encoding = 'Mdb(:), Mdb=[64 x nFreq], column major';
        end
        meta.dbFloor = cfg.dbFloor;
        meta.nDirs = nDirs;
        meta.dirs64 = dirs64;
        meta.Nfft = Nfft; meta.L = L; meta.nSH = nSH;
        meta.nFreq = nFreq; meta.nComplex = nComplex;
        meta.nFeatures = nFeatures; meta.fs = fs; meta.freqHz = freqHz;
        meta.ear = ear; meta.fold = fold; meta.latentDim = cfg.rank;
        meta.subjectIDs = subjectIDs;
        meta.trainIdx = tr; meta.valIdx = va; meta.testIdx = te;
        meta.trainIDs = subjectIDs(tr); meta.valIDs = subjectIDs(va);
        meta.testIDs = subjectIDs(te);
        meta.foldID = foldID; meta.cvSeed = cfg.seed;
        meta.sofaPath = cfg.dataDir;
        meta.vmfFile = cfg.vmfFile;
        % trainLatent columns correspond EXACTLY to meta.trainIDs.
        save(outFile,'basis','meanVec','trainLatent','eigenvalues', ...
            'explainedPercent','diagnostics','meta','-v7.3');
        fprintf('  Saved %s | %.1f s\n',outFile,toc);
        clear basis meanVec trainLatent eigenvalues explainedPercent diagnostics meta
    end
    % 4. ALL-TEST MAGNITUDE dB RMSE (64 DIRECTIONS, EVERY HELD-OUT SUBJECT)
    % This block runs even when the PCA files above were already saved/skipped.
    % It does NOT recompute PCA. It appends metrics to the existing .mat files.
    if cfg.evaluateMagnitude
        fprintf('\nEAR %d | %s | full-test dB RMSE, 64 directions, rank=%d\n', ...
            ear,cfg.targetMode,cfg.rank);
        for fold = cfg.foldsToBuild
            outFile = fullfile(cfg.outDir,sprintf('fold_%d_ear_%d.mat',fold,ear));
            assert(isfile(outFile),'Missing fixed PCA file: %s',outFile);
            T = load(outFile,'basis','meanVec','meta');
            te = testIdx{fold};
            assert(T.meta.latentDim==cfg.rank && T.meta.ear==ear && ...
                (~isfield(T.meta,'targetMode') && strcmp(cfg.targetMode,'complex_sh') || ...
                 isfield(T.meta,'targetMode') && strcmp(T.meta.targetMode,cfg.targetMode)) && ...
                isequal(T.meta.testIDs(:),subjectIDs(te)) && ...
                (strcmp(cfg.targetMode,'complex_sh') || ...
                  (isfield(T.meta,'dbFloor') && T.meta.dbFloor==cfg.dbFloor)) && ...
                isequal(size(T.basis),[nFeatures cfg.rank]) && ...
                numel(T.meanVec)==nFeatures, 'PCA file is not compatible.');
            magnitudeMetrics = evaluateMagnitudeAll( ...
                X,te,subjectIDs,T.meanVec,T.basis,Y64, ...
                cfg.dbFloor,cfg.targetMode);
            magnitudeMetrics.fold = fold;
            magnitudeMetrics.ear = ear;
            magnitudeMetrics.rank = cfg.rank;
            magnitudeMetrics.freqHz = freqHz;
            magnitudeMetrics.dirs = 64;
            magnitudeMetrics.targetMode = cfg.targetMode;
            save(outFile,'magnitudeMetrics','-append');
            pooledSq(ear,:) = pooledSq(ear,:) + magnitudeMetrics.sumSquared;
            pooledN(ear,:) = pooledN(ear,:) + magnitudeMetrics.nPoints;
            fprintf('  Fold %d: full-band PCA %.2f dB | mean baseline %.2f dB\n', ...
                fold,magnitudeMetrics.rmseDb,magnitudeMetrics.baselineRmseDb);
            clear T magnitudeMetrics
        end
        fprintf('  ALL FOLDS, ear %d: full-band PCA %.2f dB | mean baseline %.2f dB\n', ...
            ear,sqrt(pooledSq(ear,1)/pooledN(ear)), ...
            sqrt(pooledSq(ear,2)/pooledN(ear)));
    end
    clear X
end
if cfg.evaluateMagnitude && all(pooledN>0)
    fprintf('\nBOTH EARS (requested folds): full-band PCA %.2f dB | mean baseline %.2f dB\n', ...
        sqrt(sum(pooledSq(:,1))/sum(pooledN)), ...
        sqrt(sum(pooledSq(:,2))/sum(pooledN)));
end
fprintf('\nDONE (%s). PCA files include magnitudeMetrics when evaluated.\n', ...
    cfg.targetMode);

%% LOCAL FUNCTIONS
function [B,mu,trainLatent,eigenvalues,explained,orthErr] = fitTrainPCA(X,tr,R,blockRows)
    mu = single(mean(X(:,tr),2));
    Xc = bsxfun(@minus,X(:,tr),mu);
    n = size(Xc,2);
    assert(R>=1 && R<n, 'PCA rank must be less than training subject count.');
    % Dual/Gram PCA: small (nTrain x nTrain) eigendecomposition.
    % Accumulate in double precision, WITHOUT materializing a huge double X.
    G = zeros(n,n,'double');
    for a = 1:blockRows:size(Xc,1)
        idx = a:min(a+blockRows-1,size(Xc,1));
        Q = double(Xc(idx,:));
        G = G + Q.'*Q;
    end
    G = (G+G.')/2;
    [U,d] = eig(G,'vector');
    [d,ix] = sort(max(real(d),0),'descend');
    U = U(:,ix);
    assert(d(1)>0 && nnz(d>d(1)*1e-10)>=R, ...
        'Requested PCA rank exceeds numerically reliable training rank.');
    eigenvalues = d/(n-1);                  % true sample-variance eigenvalues
    explained = 100*cumsum(d)/sum(d);      % cumulative explained variance
    Ur = U(:,1:R);
    singularValues = sqrt(d(1:R)).';       % 1 x R
    B = zeros(size(X,1),R,'single');
    for a = 1:blockRows:size(Xc,1)
        idx = a:min(a+blockRows-1,size(Xc,1));
        Q = double(Xc(idx,:));
        B(idx,:) = single(bsxfun(@rdivide,Q*Ur,singularValues));
    end
    trainLatent = single(bsxfun(@times,Ur.',singularValues.'));
    % Verify B'B ~= I without large temporary doubles.
    BtB = zeros(R,R,'double');
    for a = 1:blockRows:size(B,1)
        idx = a:min(a+blockRows-1,size(B,1));
        Q = double(B(idx,:));
        BtB = BtB + Q.'*Q;
    end
    orthErr = max(abs(BtB-eye(R)),[],'all');
    assert(orthErr<1e-2,'PCA basis orthonormality check failed.');
end

function D = evaluatePCA(X,testIdx,mu,B,nSH,nFreq,L,freqHz,dbFloor)
    nc = nSH*nFreq;
    nT = numel(testIdx);
    relativeRMSE = zeros(nT,1);
    baselineRMSE = zeros(nT,1);
    numFreq = zeros(nFreq,1); denFreq = zeros(nFreq,1);
    numOrder = zeros(L+1,1); denOrder = zeros(L+1,1);
    yDirection = real_sh_matrix(L,0,0); % az=0, el=0 (radians)
    for k = 1:nT
        x = X(:,testIdx(k));
        z = B.'*(x-mu);
        xhat = mu + B*z;
        d = double(x)-double(xhat);
        xd = double(x);
        relativeRMSE(k) = norm(d)/max(norm(xd),eps);
        baselineRMSE(k) = norm(xd-double(mu))/max(norm(xd),eps);
        re = reshape(d(1:nc),nSH,nFreq);
        im = reshape(d(nc+1:end),nSH,nFreq);
        xr = reshape(xd(1:nc),nSH,nFreq);
        xi = reshape(xd(nc+1:end),nSH,nFreq);
        err2 = re.^2+im.^2;
        orig2 = xr.^2+xi.^2;
        numFreq = numFreq + sum(err2,1).';
        denFreq = denFreq + sum(orig2,1).';
        for ell = 0:L
            idx = (ell^2+1):((ell+1)^2);
            numOrder(ell+1) = numOrder(ell+1) + sum(err2(idx,:),'all');
            denOrder(ell+1) = denOrder(ell+1) + sum(orig2(idx,:),'all');
        end
        if k==1
            C = complex(xr,xi);
            Chat = reshape(complex(double(xhat(1:nc)), ...
                double(xhat(nc+1:end))),nSH,nFreq);
            mTrueDb = 20*log10(max(abs(yDirection*C),dbFloor));
            mPredDb = 20*log10(max(abs(yDirection*Chat),dbFloor));
            example = struct('subjectIndex',testIdx(k), ...
                'azDeg',0,'elDeg',0,'freqHz',freqHz, ...
                'originalDb',single(mTrueDb(:)), ...
                'reconstructedDb',single(mPredDb(:)), ...
                'magnitudeDbRMSE',sqrt(mean((mTrueDb-mPredDb).^2)));
        end
    end
    D.testRelativeRMSE = relativeRMSE;
    D.meanBaselineRelativeRMSE = baselineRMSE;
    D.frequencyRelativeRMSE = sqrt(numFreq./max(denFreq,eps)); % 2B
    D.orderRelativeRMSE = sqrt(numOrder./max(denOrder,eps));    % 2B
    D.shOrders = (0:L).';
    D.example = example;                                      % 2C
    % Caller attaches the actual SOFA subject ID for the example.
end


function M = evaluateMagnitudeAll(X,te,subjectIDs,mu,B,Y64,dbFloor,targetMode)
    nSH = size(Y64,2);
    nDirs = size(Y64,1);
    if strcmp(targetMode,'complex_sh')
        nFreq = size(X,1)/(2*nSH);
        nc = nSH*nFreq;
        meanSH = reshape(complex(double(mu(1:nc)), ...
            double(mu(nc+1:end))),nSH,nFreq);
        meanDb = 20*log10(max(abs(Y64*meanSH),dbFloor));
    else
        nFreq = size(X,1)/nDirs;
        meanDb = reshape(double(mu),nDirs,nFreq);
    end
    assert(nFreq==fix(nFreq),'Invalid target dimensions for selected mode.');
    nT = numel(te);
    perSubjectDb = zeros(nT,1);
    sumSqFreq = zeros(nFreq,1);
    sumSqFreqBase = zeros(nFreq,1);
    totalSq = zeros(1,2);
    nFull = nT*nDirs*nFreq;
    for k = 1:nT
        x = X(:,te(k));
        z = B.'*(x-mu);
        xhat = mu+B*z;
        if strcmp(targetMode,'complex_sh')
            originalSH = reshape(complex(double(x(1:nc)), ...
                double(x(nc+1:end))),nSH,nFreq);
            reconSH = reshape(complex(double(xhat(1:nc)), ...
                double(xhat(nc+1:end))),nSH,nFreq);
            trueDb = 20*log10(max(abs(Y64*originalSH),dbFloor));
            predDb = 20*log10(max(abs(Y64*reconSH),dbFloor));
        else
            trueDb = reshape(double(x),nDirs,nFreq);
            predDb = reshape(double(xhat),nDirs,nFreq);
        end
        diff2 = (trueDb-predDb).^2;
        diffBase2 = (trueDb-meanDb).^2;
        totalSq(1) = totalSq(1)+sum(diff2,'all');
        totalSq(2) = totalSq(2)+sum(diffBase2,'all');
        sumSqFreq = sumSqFreq+sum(diff2,1).';
        sumSqFreqBase = sumSqFreqBase+sum(diffBase2,1).';
        perSubjectDb(k) = sqrt(mean(diff2,'all'));
    end
    M.subjectIDs = subjectIDs(te);
    M.subjectRmseDb = perSubjectDb;
    M.frequencyRmseDb = sqrt(sumSqFreq/(nT*nDirs));
    M.baselineFrequencyRmseDb = sqrt(sumSqFreqBase/(nT*nDirs));
    M.rmseDb = sqrt(totalSq(1)/nFull);
    M.baselineRmseDb = sqrt(totalSq(2)/nFull);
    M.sumSquared = totalSq;
    M.nPoints = nFull;
    M.dbFloor = dbFloor;
    M.targetMode = targetMode;
end
