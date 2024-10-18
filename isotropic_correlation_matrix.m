function EE = isotropic_correlation_matrix(xp, xq, pp_R_LL, pp_R_NN, pp_R_XX)
    % EE = isotropic_correlation(s, transp, pp_R_LL, pp_R_NN, x1, x2)
    %   evaluate the covariance of velocity/acceleration using two point
    %   correlation functions R_LL and R_NN. the entries in covariance
    %   matrix EE are indexed
    %
    %   EE(3p+i, 3q+j) = R_ij(x_p, x_q)
    %
    %   Input:
    %       xp      [3 P] array of particle positions p = 1..P
    %       xq      [3 Q] array of particle positions q = 1..Q
    %       pp_R_LL piecewise polynomial representing R_LL(r)
    %       pp_R_NN piecewise polynomial representing R_NN(r)

    %% input validation
    arguments
        xp      (3,:)   double
        xq      (3,:)   double
        pp_R_LL (1,1)   struct
        pp_R_NN (1,1)   struct = struct()
        pp_R_XX (1,1)   struct = struct()
    end

    P = size(xp,2);
    Q = size(xq,2);

    %% evaluate R_NN if not provided using continuity
    % RNN = RLL + 1/2d/dr(r*RLL) = RLL + 1/2*r*dRLL/dr
    if isempty(fieldnames(pp_R_NN))
        pp_R_LL1    = fnder(pp_R_LL);
        R_LL        = ppval(pp_R_LL , pp_R_LL.breaks);
        R_LL1       = ppval(pp_R_LL1, pp_R_LL.breaks);
        R_NN        = R_LL + 1/2*pp_R_LL.breaks.*R_LL1;
        pp_R_NN     = spline(pp_R_LL.breaks, R_NN);
    end

    R_LL0 = ppval(pp_R_LL, 0);
    R_NN0 = ppval(pp_R_NN, 0);

    %% make skew symmetric component if missing
    if isempty(fieldnames(pp_R_XX))
        pp_R_XX = spline(pp_R_LL.breaks, zeros(size(pp_R_LL.breaks)));
    end

    %% iterate over particles
    EE  = zeros([3 P 3 Q]);
    for p = 1 : P
        %% get distance to other particles
        rvec    = xq - xp(:,p);
        r       = sqrt(sum(rvec.^2,1));
        rhat    = rvec./r;

        %% interpolate
        R_LL    = ppval(pp_R_LL, r);
        R_NN    = ppval(pp_R_NN, r);
        R_XX    = ppval(pp_R_XX, r);
        
        %% check covariance
        %{
        if any(R_NN>R_NN0)
            fprintf('R_NN > R_NN(0) at %d data points\n', nnz(R_NN>R_NN0));
        end
        if any(R_LL>R_LL0)
            fprintf('R_LL > R_LL(0) at %d data points\n', nnz(R_LL>R_LL0));
        end
        %}
        %% evaluate correlation tensor
        % Rij = rirj R_LL + (dij - rirj)R_NN
        %     = rirj (R_LL-R_NN) + dij R_NN
        % special case, r=0, rirj = dij/3
        %   Rij = dij/3 * (R_LL-R_NN) + dij R_NN
        %       = dij/3 * (RLL + 2 R_NN)
        R_LL        = reshape(R_LL, [1 1 Q]);
        R_NN        = reshape(R_NN, [1 1 Q]);
        R_XX        = reshape(R_XX, [1 1 Q]);
        rirj        = reshape(rhat, [3 1 Q]) .* reshape(rhat, [1 3 Q]);
        eijk_rk     = skew(rhat);
        
        % since RLL=RNN at r=0, set rirj(:,:,r==0)=0
        r0          = r==0;
        rirj(:,:,r0)= 0;
        eijk_rk(:,:,r0)=0;
        EE(:,p,:,:) = rirj.*(R_LL-R_NN) + eye(3).*R_NN + eijk_rk.*R_XX; 
    end
    EE = reshape(EE, [3*P 3*Q]);
end
