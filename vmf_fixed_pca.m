clear; clc;

cfg.rootDir = '/Users/one/Study/HRTF modeling /Matlab and datasets/hrtf-vmf-modeling';
cfg.fold = 1;
cfg.ear = 1;
cfg.rangeHz = [2000 10000];  % [2000 10000] or [200 18000]
cfg.M = 32;                   % 32, 64, 128, or 256
cfg.K = 10;
cfg.rank = 32;
cfg.seed = 42;
cfg.maxEpochs = 160;
cfg.batchSize = 8;
cfg.patience = 30;
cfg.minDelta = 1e-5;
cfg.lrEncoder = 4e-4;
cfg.encoderPenalty = 2e-5;
cfg.gradClip = 5;
cfg.compHidden = 24;
cfg.compDim = 16;
cfg.headHidden = 64;
cfg.dbFloor = 1e-4;
cfg.retrain = false;  % false: reuse matching checkpoint; true: retrain

cfg.vmfFile = fullfile(cfg.rootDir,'resultsbackups','vmf_fixed_K=10_full.mat');
cfg.pcaDir = fullfile(cfg.rootDir,'results','magnitude_linear_nmse_pca_basis_R32');
cfg.dataDir = fullfile(fileparts(cfg.rootDir),'HUTUBS','HRIRs');
cfg.outDir = fullfile(cfg.rootDir,'results','vmf_fixed_frequency');
selectionFile = fullfile(cfg.outDir,sprintf('frequency_%g_%g_M%d_fold%d_ear%d.mat', ...
    cfg.rangeHz(1),cfg.rangeHz(2),cfg.M,cfg.fold,cfg.ear));
pcaFile = fullfile(cfg.pcaDir,sprintf('fold_%d_ear_%d.mat',cfg.fold,cfg.ear));
outFile = fullfile(cfg.outDir,sprintf('fixed_pca_%g_%g_M%d_fold%d_ear%d.mat', ...
    cfg.rangeHz(1),cfg.rangeHz(2),cfg.M,cfg.fold,cfg.ear));

assert(ismember(cfg.M,[32 64 128 256]) && ...
    (isequal(cfg.rangeHz,[2000 10000]) || isequal(cfg.rangeHz,[200 18000])), ...
    'Choose one of the two supported frequency ranges and M=32/64/128/256.');
assert(isfile(cfg.vmfFile) && isfile(pcaFile) && isfile(selectionFile), ...
    'Missing vMF, PCA, or frequency selection file. Run hrtf_select_frequencies first.');
assert(exist('SOFAload','file')~=0 && exist('real_sh_matrix','file')~=0 && ...
    exist('fibonacci_sphere','file')~=0, ...
    'Add SOFAload, real_sh_matrix and fibonacci_sphere to the MATLAB path.');

D = load(cfg.vmfFile,'allModels','subjectIDs','frequencies','freqBins');
S = load(selectionFile,'selection');
sel = S.selection;
P = load(pcaFile,'basis','meanVec','meta');
pm = P.meta;
tr = double(pm.trainIdx(:));
va = double(pm.valIdx(:));
te = double(pm.testIdx(:));
assert(strcmp(char(pm.targetMode),'magnitude_linear_nmse') && ...
    pm.fold==cfg.fold && pm.ear==cfg.ear && pm.latentDim==cfg.rank && ...
    pm.L==16 && pm.Nfft==4096 && pm.nFreq==2049 && pm.nDirs==64 && ...
    abs(double(pm.dbFloor)-cfg.dbFloor)<1e-12 && ...
    isequal(double(D.subjectIDs(:)),double(pm.subjectIDs(:))) && ...
    isequal(size(D.allModels),[numel(D.subjectIDs),numel(D.frequencies),2]) && ...
    numel(tr)==70 && numel(va)==10 && numel(te)==16 && ...
    isempty(intersect(tr,va)) && isempty(intersect(tr,te)) && isempty(intersect(va,te)), ...
    'PCA basis or subject split is incompatible with the vMF dataset.');
assert(sel.fold==cfg.fold && sel.ear==cfg.ear && sel.M==cfg.M && ...
    isequal(double(sel.rangeHz(:)),cfg.rangeHz(:)) && ...
    isequal(double(sel.trainIdx(:)),tr) && ...
    isequal(double(sel.trainSubjectIDs(:)),double(D.subjectIDs(tr))), ...
    'Selection belongs to another fold, ear, range, or subject split.');

vmfIdx = double(sel.vmfIdx(:));
vmfHz = double(D.frequencies(:));
pcaHz = double(pm.freqHz(:));
selectedHz = double(sel.freqHz(:));
fftBins = double(sel.fftBins(:));
assert(numel(vmfIdx)==cfg.M && numel(unique(vmfIdx))==cfg.M && ...
    all(vmfIdx>=1 & vmfIdx<=numel(vmfHz)) && all(vmfIdx==round(vmfIdx)) && ...
    all(diff(vmfIdx)>0) && all(selectedHz>=cfg.rangeHz(1) & ...
    selectedHz<=cfg.rangeHz(2)) && ...
    max(abs(vmfHz(vmfIdx)-selectedHz))<0.05 && ...
    all(fftBins>=2 & fftBins<=numel(pcaHz)) && ...
    numel(unique(fftBins))==cfg.M && max(abs(pcaHz(fftBins)-selectedHz))<0.05, ...
    'Selected frequency indices are inconsistent with the source FFT grid.');
if isfield(D,'freqBins') && numel(D.freqBins)==numel(vmfHz)
    sourceBins = double(D.freqBins(:));
    if any(sourceBins(vmfIdx)~=fftBins)
        warning('vMF freqBins metadata differs from PCA-derived FFT indices.');
    end
end

fprintf('Fixed frequencies: %g-%g Hz | M=%d | FFT error %.6g Hz\n', ...
    cfg.rangeHz,cfg.M,max(abs(pcaHz(fftBins)-selectedHz)));

B = single(P.basis);
mu = single(P.meanVec(:));
assert(isequal(size(B),[64*2049 cfg.rank]) && numel(mu)==64*2049 && ...
    norm(double(B')*double(B)-eye(cfg.rank),'fro')<1e-3, ...
    'Invalid rank-32 PCA basis.');
[dirs,az,el] = fibonacci_sphere(64);
assert(max(abs(double(pm.dirs64(:))-double(dirs(:))))<1e-10, ...
    'Output directions disagree with PCA basis.');
Y64 = real_sh_matrix(16,az,el);

if isfile(outFile) && ~cfg.retrain
    T = load(outFile,'report');
    savedCfg = T.report.cfg;
    savedCfg.retrain = false;
    currentCfg = cfg;
    currentCfg.retrain = false;
    assert(isfield(T,'report') && isequaln(savedCfg,currentCfg) && ...
        isequal(double(T.report.selection.vmfIdx(:)),vmfIdx), ...
        'Existing checkpoint has different settings; set cfg.retrain=true.');
    report = T.report;
    fprintf('Reusing checkpoint: %s\n',outFile);
    fprintf('Mean %.2f%% | PCA oracle %.2f%% | Fixed PCA %.2f%% | epoch %d\n', ...
        100*report.validation.mean,100*report.validation.PCAoracle, ...
        100*report.validation.fixedPCA,report.bestEpoch);
else
    [Xtr,Utr] = collectInputs(D,tr,cfg.ear,vmfIdx,cfg.K);
    [Xva,Uva] = collectInputs(D,va,cfg.ear,vmfIdx,cfg.K);
    kappas = double(Xtr(5,:,:,:));
    kappaMean = mean(kappas(:));
    kappaStd = max(std(kappas(:)),1e-4);
    [Xtr,Utr] = normalizeInputs(Xtr,Utr,kappaMean,kappaStd,[],[]);
    uMean = mean(Utr,3);
    uStd = std(Utr,0,3);
    uStd(uStd<1e-4) = 1;
    Utr = bsxfun(@rdivide,bsxfun(@minus,Utr,uMean),uStd);
    [Xva,Uva] = normalizeInputs(Xva,Uva,kappaMean,kappaStd,uMean,uStd);

    fprintf('Loading train and validation HRTFs...\n');
    Atr = loadTargets(cfg.dataDir,D.subjectIDs,tr,cfg.ear,Y64,cfg.dbFloor,pm.fs);
    Ava = loadTargets(cfg.dataDir,D.subjectIDs,va,cfg.ear,Y64,cfg.dbFloor,pm.fs);
    Etr = single(sum(double(Atr).^2,1));
    Eva = single(sum(double(Ava).^2,1));
    Ztr = single(double(B')*(double(Atr)-double(mu)));
    Zva = single(double(B')*(double(Ava)-double(mu)));
    zScale = single(sqrt(mean(double(Ztr(:)).^2)));
    assert(all(Etr>0) && all(Eva>0) && zScale>0,'Invalid training targets.');
    meanVal = mean(sum((double(Ava)-double(mu)).^2,1)./double(Eva));
    oracleVal = mean(sum((double(Ava)-double(mu)-double(B)*double(Zva)).^2,1)./double(Eva));

    rng(cfg.seed+1000*cfg.ear+cfg.fold,'twister');
    encoder.comp = initMLP(5,cfg.compHidden,cfg.compDim);
    encoder.head = initMLP((cfg.compDim+1)*cfg.M,cfg.headHidden,cfg.rank);
    encoder.head.W2 = dlarray(single(0.02*extractdata(encoder.head.W2)));
    encoder.head.b2 = dlarray(zeros(cfg.rank,1,'single'));
    Xperm = Xtr(:,:,:,1);
    for m=1:cfg.M
        Xperm(:,:,m,:) = Xperm(:,randperm(cfg.K),m,:);
    end
    z0 = double(extractdata(forwardEncoder(encoder,Xtr(:,:,:,1),Utr(:,:,1),cfg)));
    z1 = double(extractdata(forwardEncoder(encoder,Xperm,Utr(:,:,1),cfg)));
    assert(max(abs(z0(:)-z1(:)))<1e-4,'Component permutation invariance failed.');

    rng(cfg.seed+6000+cfg.fold,'twister');
    [encoder,history,bestEpoch,valA] = trainA(encoder,Xtr,Utr,Ztr,Etr, ...
        Xva,Uva,Zva,Eva,zScale,oracleVal,cfg);
    trainResidual = mean(sum((double(Atr)-double(mu)-double(B)*double(Ztr)).^2,1)./double(Etr));
    trainAVal = scoreA(encoder,Xtr,Utr,Ztr,Etr,zScale,trainResidual,cfg);
    predZ = double(zScale)*double(extractdata(forwardEncoder(encoder,Xva,Uva,cfg)));
    predA = double(mu)+double(B)*predZ;
    reconstructedNMSE = mean(sum((predA-double(Ava)).^2,1)./double(Eva));
    assert(abs(reconstructedNMSE-valA)<1e-4, ...
        'Full reconstruction NMSE disagrees with score-space NMSE.');

    fprintf('\nVALIDATION NMSE (M=%d, %g-%g Hz)\n',cfg.M,cfg.rangeHz);
    fprintf('Mean          %.2f%%\n',100*meanVal);
    fprintf('PCA Oracle    %.2f%%\n',100*oracleVal);
    fprintf('Fixed PCA     %.2f%% | epoch %d\n',100*valA,bestEpoch);

    report = struct();
    report.cfg = cfg;
    report.selection = sel;
    report.pcaFile = pcaFile;
    report.subjectIDs = double(D.subjectIDs(:));
    report.trainIdx = tr;
    report.valIdx = va;
    report.testIdx = te;
    report.kappaMean = kappaMean;
    report.kappaStd = kappaStd;
    report.scaleMean = uMean;
    report.scaleStd = uStd;
    report.zScale = zScale;
    report.encoder = exportParams(encoder);
    report.history = history;
    report.bestEpoch = bestEpoch;
    report.validation = struct('mean',meanVal,'PCAoracle',oracleVal, ...
        'fixedPCA',valA,'trainFixedPCA',trainAVal);
    report.testOpened = false;
    save(outFile,'report','-v7.3');
    fprintf('Saved model: %s\n',outFile);
end

%% Visualization

visualRootDir = '/Users/one/Study/HRTF modeling /Matlab and datasets/hrtf-vmf-modeling';
visualFold = 1;
visualEar = 1;
visualRangeHz = [200 18000];   % [2000 10000] or [200 18000]
visualM = 32;                    % 32, 64, 128, or 256
visualSubjectID = 3;

visualDirectionsDeg = [0 0; 90 0];
visualFrequencyLimitsHz = [200 18000];
visualDbLimits = [-25 20];

showObservedFrequencies = true;
observedBandWidthHz = 14;        % Width of each vertical band (Hz)
observedAlpha = 0.5;            % Transparency: 0 = invisible, 1 = opaque
observedColor = [0.15 0.45 0.85];

visualOutFile = fullfile(visualRootDir, 'results', 'vmf_fixed_frequency', ...
    sprintf('fixed_pca_%g_%g_M%d_fold%d_ear%d.mat', ...
    visualRangeHz(1), visualRangeHz(2), visualM, visualFold, visualEar));

assert(isfile(visualOutFile), 'Model checkpoint not found: %s', visualOutFile);
assert(exist('SOFAload','file') ~= 0 && ...
       exist('real_sh_matrix','file') ~= 0 && ...
       exist('fibonacci_sphere','file') ~= 0, ...
       'Required functions are missing from the MATLAB path.');

Tvis = load(visualOutFile, 'report');
R = Tvis.report;
c = R.cfg;

assert(c.fold == visualFold && c.ear == visualEar && ...
       c.M == visualM && ...
       isequal(double(c.rangeHz(:)), double(visualRangeHz(:))), ...
       'Checkpoint settings do not match visualization settings.');

Pv = load(R.pcaFile, 'basis', 'meanVec', 'meta');
Dv = load(c.vmfFile, 'allModels', 'subjectIDs');

ids = double(R.valIdx(:));
subjectIDs = double(Dv.subjectIDs(:));

ix = find(subjectIDs(ids) == visualSubjectID, 1);

if isempty(ix)
    ix = 1;
    fprintf('pp%d not in validation; showing pp%d instead.\n', ...
        visualSubjectID, subjectIDs(ids(ix)));
end

[dirs, az, el] = fibonacci_sphere(64);
Y64 = real_sh_matrix(16, az, el);

[X, U] = collectInputs(Dv, ids(ix), c.ear, R.selection.vmfIdx, c.K);
[X, U] = normalizeInputs(X, U, R.kappaMean, R.kappaStd, ...
    R.scaleMean, R.scaleStd);

truth = double(loadTargets(c.dataDir, Dv.subjectIDs, ids(ix), ...
    c.ear, Y64, c.dbFloor, Pv.meta.fs));

meanMap = double(Pv.meanVec(:));
Bvis = double(Pv.basis);

encVis = restoreParams(R.encoder);
z = double(R.zScale) * ...
    double(extractdata(forwardEncoder(encVis, X, U, c)));

pred = meanMap + Bvis * z;
oracle = meanMap + Bvis * (Bvis' * (truth - meanMap));

plots = {truth, meanMap, pred, oracle};
labels = {'Original', 'Mean', 'Fixed PCA', 'PCA Oracle'};

colors = [
    0.10 0.10 0.10
    0.77 0.45 0.20
    0.65 0.20 0.65
    0.28 0.62 0.39
];

id = subjectIDs(ids(ix));
E = sum(truth.^2);

fprintf('Visualization pp%d | Fixed PCA %.2f%% | Oracle %.2f%%\n', ...
    id, 100*sum((pred-truth).^2)/E, ...
    100*sum((oracle-truth).^2)/E);

observedHz = double(R.selection.freqHz(:));
observedHz = observedHz( ...
    observedHz >= visualFrequencyLimitsHz(1) & ...
    observedHz <= visualFrequencyLimitsHz(2));

figure('Color','w', ...
    'Name',sprintf('Fixed PCA | %g-%g Hz | M%d | pp%d', ...
    c.rangeHz, c.M, id));

tiledlayout(1, size(visualDirectionsDeg,1), ...
    'TileSpacing','compact','Padding','compact');

for j = 1:size(visualDirectionsDeg,1)

    aa = deg2rad(visualDirectionsDeg(j,1));
    ee = deg2rad(visualDirectionsDeg(j,2));

    target = [cos(ee)*cos(aa); cos(ee)*sin(aa); sin(ee)];
    [~,d] = max(double(dirs)*target);

    ax = nexttile;
    hold(ax, 'on');

    xlim(ax, visualFrequencyLimitsHz);
    ylim(ax, visualDbLimits);

    hObs = [];

    if showObservedFrequencies

        yl = ylim(ax);
        halfWidth = observedBandWidthHz / 2;

        for k = 1:numel(observedHz)

            f = observedHz(k);

            xPatch = [f-halfWidth, f+halfWidth, ...
                      f+halfWidth, f-halfWidth];

            yPatch = [yl(1), yl(1), yl(2), yl(2)];

            hPatch = patch(ax, xPatch, yPatch, observedColor, ...
                'FaceAlpha', observedAlpha, ...
                'EdgeColor', 'none', ...
                'HandleVisibility', 'off');

            if k == 1
                hObs = hPatch;
                hObs.HandleVisibility = 'on';
                hObs.DisplayName = 'Observed vMF frequencies';
            end
        end
    end

    hLines = gobjects(numel(plots), 1);

    for k = 1:numel(plots)

        H = reshape(plots{k}, [64 2049]);

        Hdb = 20*log10(max(H(d,:).', c.dbFloor));

        hLines(k) = plot(ax, double(Pv.meta.freqHz(:)), Hdb, ...
            'Color', colors(k,:), ...
            'LineWidth', 1.25, ...
            'DisplayName', labels{k});
    end

    xlim(ax, visualFrequencyLimitsHz);
    ylim(ax, visualDbLimits);

    grid(ax, 'on');
    ax.Layer = 'top';

    xlabel(ax, 'Frequency (Hz)');
    ylabel(ax, 'Magnitude (dB)');

    title(ax, sprintf('pp%d | az %.0f°, el %.0f°', ...
        id, visualDirectionsDeg(j,1), visualDirectionsDeg(j,2)));

    if j == 1
        if ~isempty(hObs)
            legend(ax, [hLines; hObs], ...
                [labels, {'Observed vMF frequencies'}], ...
                'Location', 'best');
        else
            legend(ax, hLines, labels, 'Location', 'best');
        end
    end

end

%% Functions
function [X,U] = collectInputs(D,ids,ear,bins,K)
    M = numel(bins);
    N = numel(ids);
    X = zeros(5,K,M,N,'single');
    U = zeros(1,M,N,'single');
    for i=1:N
        for m=1:M
            vm = D.allModels{ids(i),bins(m),ear};
            assert(~isempty(vm),'Missing vMF mixture.');
            pi = double(vm.pi(:));
            dirs = double(vm.mu);
            kappa = double(vm.kappa(:));
            scale = double(vm.scale);
            assert(numel(pi)==K && isequal(size(dirs),[K 3]) && ...
                numel(kappa)==K && all(isfinite([pi;dirs(:);kappa;scale])) && ...
                all(pi>=0) && all(kappa>=0) && scale>=0 && abs(sum(pi)-1)<1e-2, ...
                'Invalid vMF parameters.');
            X(:,:,m,i) = single([pi.';dirs.';log1p(kappa).']);
            U(1,m,i) = single(log1p(scale));
        end
    end
end

function [X,U] = normalizeInputs(X,U,kappaMean,kappaStd,scaleMean,scaleStd)
    X(5,:,:,:) = single((double(X(5,:,:,:))-kappaMean)/kappaStd);
    if ~isempty(scaleMean)
        U = bsxfun(@rdivide,bsxfun(@minus,U,scaleMean),scaleStd);
    end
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

function p = initMLP(nIn,nHidden,nOut)
    p.W1 = dlarray(single(randn(nHidden,nIn)*sqrt(2/nIn)));
    p.b1 = dlarray(zeros(nHidden,1,'single'));
    p.W2 = dlarray(single(randn(nOut,nHidden)*sqrt(1/nHidden)));
    p.b2 = dlarray(zeros(nOut,1,'single'));
end

function y = mlp(p,x)
    y = p.W2*relu(p.W1*x+p.b1)+p.b2;
end

function z = forwardEncoder(enc,X,U,cfg)
    K = cfg.K;
    M = cfg.M;
    N = size(X,4);
    assert(size(X,1)==5 && size(X,2)==K && size(X,3)==M && ...
        size(U,1)==1 && size(U,2)==M && size(U,3)==N);
    comp = mlp(enc.comp,dlarray(reshape(X,[5 K*M*N])));
    comp = reshape(comp,[cfg.compDim K M*N]);
    pi = dlarray(reshape(X(1,:,:,:),[1 K M*N]));
    pooled = reshape(sum(comp.*pi,2),[cfg.compDim M N]);
    bandInput = cat(1,pooled,dlarray(single(U)));
    z = mlp(enc.head,reshape(bandInput,[(cfg.compDim+1)*M N]));
end

function [loss,grads] = lossA(enc,X,U,Z,E,zScale,cfg)
    z = single(zScale)*forwardEncoder(enc,X,U,cfg);
    d = z-dlarray(single(Z));
    loss = mean(sum(d.^2,1)./dlarray(single(E)),'all')+ ...
        cfg.encoderPenalty*(sum(enc.head.W1.^2,'all')+sum(enc.comp.W1.^2,'all'));
    grads = dlgradient(loss,enc);
end

function nmse = scoreA(enc,X,U,Z,E,zScale,oracle,cfg)
    N = size(X,4);
    errors = zeros(1,N);
    for j=1:cfg.batchSize:N
        ix = j:min(j+cfg.batchSize-1,N);
        z = double(zScale)*double(extractdata(forwardEncoder(enc,X(:,:,:,ix),U(:,:,ix),cfg)));
        errors(ix) = sum((z-double(Z(:,ix))).^2,1)./double(E(ix));
    end
    nmse = oracle+mean(errors);
end

function [enc,h,bestEpoch,bestVal] = trainA(enc,Xtr,Utr,Ztr,Etr,Xva,Uva,Zva,Eva,zScale,oracleVal,cfg)
    N = size(Xtr,4);
    avg = [];
    avgSq = [];
    iteration = 0;
    stale = 0;
    h.train = nan(cfg.maxEpochs,1);
    h.val = nan(cfg.maxEpochs,1);
    bestEpoch = 0;
    bestVal = scoreA(enc,Xva,Uva,Zva,Eva,zScale,oracleVal,cfg);
    bestEnc = enc;
    for epoch=1:cfg.maxEpochs
        order = randperm(N);
        epochLoss = 0;
        for j=1:cfg.batchSize:N
            ix = order(j:min(j+cfg.batchSize-1,N));
            [loss,g] = dlfeval(@lossA,enc,Xtr(:,:,:,ix),Utr(:,:,ix),Ztr(:,ix),Etr(ix),zScale,cfg);
            assert(isfinite(double(extractdata(loss))),'Nonfinite A loss.');
            g = clipGradients(g,cfg.gradClip);
            iteration = iteration+1;
            [enc,avg,avgSq] = adamupdate(enc,g,avg,avgSq,iteration,cfg.lrEncoder);
            epochLoss = epochLoss+double(extractdata(loss))*numel(ix);
        end
        h.train(epoch) = epochLoss/N;
        h.val(epoch) = scoreA(enc,Xva,Uva,Zva,Eva,zScale,oracleVal,cfg);
        if epoch==1 || mod(epoch,10)==0
            fprintf('A %3d | objective %.5f | VAL %.5f\n',epoch,h.train(epoch),h.val(epoch));
        end
        if h.val(epoch)<bestVal-cfg.minDelta
            bestVal = h.val(epoch);
            bestEpoch = epoch;
            bestEnc = enc;
            stale = 0;
        else
            stale = stale+1;
            if stale>=cfg.patience,break;end
        end
    end
    enc = bestEnc;
    h.train = h.train(1:epoch);
    h.val = h.val(1:epoch);
end

function g = clipGradients(g,maxNorm)
    scale = min(1,maxNorm/sqrt(gradientNorm2(g)+eps));
    g = scaleTree(g,single(scale));
end

function norm2 = gradientNorm2(p)
    if isstruct(p)
        norm2 = 0;
        fields = fieldnames(p);
        for j=1:numel(fields)
            norm2 = norm2+gradientNorm2(p.(fields{j}));
        end
    else
        v = double(extractdata(p));
        norm2 = sum(v(:).^2);
    end
end

function p = scaleTree(p,factor)
    if isstruct(p)
        fields = fieldnames(p);
        for j=1:numel(fields)
            p.(fields{j}) = scaleTree(p.(fields{j}),factor);
        end
    else
        p = p*factor;
    end
end

function p = exportParams(p)
    if isstruct(p)
        fields = fieldnames(p);
        for j=1:numel(fields)
            p.(fields{j}) = exportParams(p.(fields{j}));
        end
    else
        p = single(extractdata(p));
    end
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
