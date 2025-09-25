function addTrainingData(obj, pos, vel, ind)
    % addTrainingData(pos, vel, ind)
    % adds training data to build a two point correlation function
    % 
    % correlation is built from all possible pairs of points 
    % taken from the provided data at different time lags
    % 
    % Input:
    %   pos    (:,:) 
    %       if obj.timeDimension = false, 
    %           pos is (3,P) double array of 3D spatial coordinates of P scattered data points
    %       if obj.timeDimension = true, 
    %           pos is (4,P) array of 3D spatial coordinates + 1 time coordinate of scattered data points
    %   vel    (3,:)
    %       3D velocity data sampled at each point 
    %   ind    (1,:)
    %       integer index identifying each trajectory
    arguments
        obj     (1,1)   IsotropicGP
        pos     (:,:)   double
        vel     (3,:)   double
        ind     (1,:)   double
    end
    
    % pos, vel and ind must be right size
    assert(size(pos,1) == obj.inputDimension, 'pos must be a %d x P matrix', obj.inputDimension);
    assert(size(vel,1) == obj.spatialDimension, 'vel must be a %d x P matrix', obj.spatialDimension);
    P = size(pos,2);
    assert(size(vel,2) == P, 'vel must have same number of columns as pos');
    assert(size(ind,2) == P, 'ind must have same number of columns as pos');

    %% compute Reynolds decomposition
    vel             = vel - obj.meanFlow(pos);

    %% add to variance estimate
    % exclude NaN data
    ok              = all(isfinite(vel), 1);
    obj.u_var_sum   = obj.u_var_sum + sum(vel(:, ok).^2, 'all')/3;
    obj.n_var_sum   = obj.n_var_sum + nnz(ok);

    %% evaluate all particle pairs from provided data in histogram
    r_edges         = obj.r_edges;
    n_r             = obj.n_r;
    r_hist          = zeros(obj.n_r, obj.n_lags);
    r2_sum          = zeros(obj.n_r, obj.n_lags);
    DLL_sum         = zeros(obj.n_r, obj.n_lags);
    DNN_sum         = zeros(obj.n_r, obj.n_lags);
    SLL_sum         = zeros(obj.n_r, obj.n_lags);
    SNN_sum         = zeros(obj.n_r, obj.n_lags);

    %% accumulate in chunks to control memory usage
    maxpairs        = 5e3;
    prange          = 1 : P;
    chunksize       = ceil(maxpairs/P);
    n_chunks        = ceil(P / chunksize);
    chunksize       = chunksize*ones(1,n_chunks);
    chunksize(end)  = P - sum(chunksize(1:end-1));
    prange          = mat2cell(prange, 1, chunksize);
    
    parfor chunk = 1 : n_chunks
        %% exhaustively index all particle pairs
        [pp,qq]     = ndgrid(prange{chunk}, 1:P);
        pp          = pp(:);
        qq          = qq(:);
        % exclude the self contribution, since this
        % biases statistics due to Lagrangian correlation
        % and measurement noise
        ok          = ind(1,pp) ~= ind(1,qq);% | (m==n);
        % exclude NaN and Inf data
        okpp        = all(isfinite(pos(:,pp)),1) & all(isfinite(vel(:,pp)),1);
        okqq        = all(isfinite(pos(:,qq)),1) & all(isfinite(vel(:,qq)),1);
        ok          = ok & okpp & okqq;
        % select only valid pairs
        pp          = pp(ok,1);
        qq          = qq(ok,1);
        n_pairs     = numel(pp);

        %% evaluate pairwise displacement
        % unit vector of displacement
        delta_pq    = pos{n}(:,qq) - pos{m}(:,pp);
        r2          = dot(delta_pq, delta_pq, 1);
        r           = sqrt(r2);
        rhat        = delta_pq ./ r;
        assert(all(r>0), 'expected no pairs to coincide');

        %% evaluate pairwise time lag
        if obj.timeDimension
            tau_pq  = pos(4,qq) - pos(4,pp);
            [~,ilag]= ismember(tau_pq, obj.lags);
            assert(all(ilag > 0), 'found pair with lag not in obj.lags');
        else
            ilag    = ones(1, n_pairs);
        end

        %% velocity sum and difference for each pair
        DeltaU      = vel(:, pp) - vel(:,qq);
        SigmaU      = vel(:, pp) + vel(:,qq);

        % project onto longitudinal and transverse components
        DLL         = dot(rhat, DeltaU, 1).^2;
        DNN         = 1/2*(dot(DeltaU, DeltaU, 1) - DLL);
        SLL         = dot(rhat, SigmaU, 1).^2;
        SNN         = 1/2*(dot(SigmaU, SigmaU, 1) - SLL);
        
        %% accumulate in histogram
        [r_hist_tau,~,rbin] = histcounts(r, r_edges);
        ok          = rbin >= 1 & rbin <= n_r;
        histbin     = [rbin(1,ok); ilag(1,ok)]';

        DLL_sum     = DLL_sum + accumarray(histbin, DLL(1,ok)', [obj.n_r obj.n_lags]);
        DNN_sum     = DNN_sum + accumarray(histbin, DNN(1,ok)', [obj.n_r obj.n_lags]);
        SLL_sum     = SLL_sum + accumarray(histbin, SLL(1,ok)', [obj.n_r obj.n_lags]);
        SNN_sum     = SNN_sum + accumarray(histbin, SNN(1,ok)', [obj.n_r obj.n_lags]);
        r2_sum      = r2_sum  + accumarray(histbin,  r2(1,ok)', [obj.n_r obj.n_lags]);
        r_hist      = r_hist  + r_hist_tau(:);
    end

    %% accumulate in object
    obj.r_hist  = obj.r_hist        + r_hist; %#ok<*PROPLC> 
    obj.r2_sum  = obj.r2_sum        + r2_sum;
    obj.DLL_sum = obj.DLL_sum       + DLL_sum;
    obj.DNN_sum = obj.DNN_sum       + DNN_sum;
    obj.SLL_sum = obj.SLL_sum       + SLL_sum;
    obj.SNN_sum = obj.SNN_sum       + SNN_sum;
end