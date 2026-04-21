function scale = dataObjectivePreconditioner(obj, pos)
    % scale = dataObjectivePreconditioner(obj, pos)
    %
    % generate diagonal preconditioning matrix for dataObjective
    %
    % Input:
    %   pos     (3,P)   positions of input points
    % Output:
    %   H_diag  (:,1)   preconditioner value for each process weight

    P = size(pos, 2); % Number of input points
    
    scale = 1;%ones(2*prod(obj.n_x),1);
    return;

    fprintf('   computing preconditioning...\n');
    
    % compute diagonal elements of Hessian of dataObjective
    H_diag = 1; % Hessian of 0.5w'w term is just identity matrix
    I313   = reshape(eye(3), [3 1 3]);
    sqrtN  = sqrt(prod(obj.n_x));

    for p = 1 : P
        % find diagonal elements of Hessian
        %  L' * Phi' * Phi * L
        %
        % for each velocity component at position pos(:,p)
        % evaluate process weights like
        %   w = Phi(pos(:,p))' * [1;0;0]
        % then compute sum of normalised process weights like
        %   eta = L^-1 w
        response = obj.designMatrixTranspose(pos(:,p), I313);
        response = pagemtimes(obj.kernelFactor*sqrtN, 'ctranspose', response, 'none');
        response = obj.toVectorWeights(response);
        H_diag   = H_diag + sum(response.^2, 2) / obj.noiseVariance;
        fprintf('%d/%d\n',p,P);
    end

    scale  = 1./sqrt(H_diag); % weights get scaled by 1./sqrt(diag(H))
