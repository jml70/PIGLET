function [a_four, gradphi] = convectiveAccelerationField(obj, u_four, t_four)
    % compute convective component of the material derivative
    % velocity field represented by weights
    %       a(x) = (u.grad)u
    % where u(x) = Phi(x)*weights
    % and Phi(x) is the design matrix (Fourier basis functions)
    %
    % optionally, compute the gradient of
    %  phi = sum(aweights .* conj(t_four), [1 3 4 5])
    % with respect to the process weights
    %
    % Input:
    %   u_four     (3,T,:,:,:) double
    %               process weights for each Fourier mode
    %   t_four     (3,T,:,:,:) double, optional
    %               test function in Fourier space
    % Output:
    %   a_four     (3,T,:,:,:) double
    %               acceleration weights for each Fourier mode
    %   gradphi    (3,T,:,:,:) double, optional
    %               gradient of phi with respect to process weights
    %

    arguments
        obj     (1,1)       HomogeneousGP
        u_four  (3,:,:,:,:) double 
        t_four  (3,:,:,:,:) double = []
    end
    T           = size(u_four,2); % number of realisations
    assert(isequal(size(u_four), [3, T, obj.n_x]), ...
        'size of u_four should be (3,%d,%d,%d,%d)', T, obj.n_x(1), obj.n_x(2), obj.n_x(3));
    if nargout > 1
        assert(~isempty(t_four), 't_four must be provided to compute gradphi');
        assert(isequal(size(t_four), [3, T, obj.n_x]), ...
            'size of t_four should be (3,%d,%d,%d,%d)', T, obj.n_x(1), obj.n_x(2), obj.n_x(3));
    end

    %% ensure conjugate symmetry of input
    ik1p        = [1 obj.n_x(1):-1:2];
    ik2p        = [1 obj.n_x(2):-1:2];
    ik3p        = [1 obj.n_x(3):-1:2];
    u_four      = 0.5*(u_four + conj(u_four(:,:,ik1p,ik2p,ik3p)));
    if ~isempty(t_four)
        t_four  = 0.5*(t_four + conj(t_four(:,:,ik1p,ik2p,ik3p)));
    end

    %% compute (u.grad)u field in physical space
    % define derivative operators in Fourier space
    k1vec       = reshape(obj.k1vec, [1,1,obj.n_x(1),1,1]); % 1,1,n1,1,1
    k2vec       = reshape(obj.k2vec, [1,1,1,obj.n_x(2),1]); % 1,1,1,n2,1
    k3vec       = reshape(obj.k3vec, [1,1,1,1,obj.n_x(3)]); % 1,1,1,1,n3
    Dx          = {1i*k1vec,1i*k2vec,1i*k3vec};
    ik1p        = [1 obj.n_x(1):-1:2];
    ik2p        = [1 obj.n_x(2):-1:2];
    ik3p        = [1 obj.n_x(3):-1:2];
    
    % compute derivative in physical space
    a_four      = complex(zeros([3 T obj.n_x])); % 3,T,n1,n2,n3
    for t = 1 : T
        % compute convective acceleration for t-th realisation in physical space
        for j = 1 : 3
            u_j                 = ifftn(u_four(j,t,:,:,:)); % n1,n2,n3
            for i = 1 : 3
                % compute convective acceleration for i-th component of velocity
                % in physical space
                dui_dxj         = ifftn(u_four(i,t,:,:,:).* Dx{j}); % 3,T,n1,n2,n3
                a_four(i,t,:,:,:)= a_four(i,t,:,:,:) + u_j .* dui_dxj; % 1,1,n1,n2,n3
            end
        end
        % transform back to Fourier space
        for i = 1 : 3
            a_four(i,t,:,:,:) = fftn(a_four(i,t,:,:,:)); % 1,1,n1,n2,n3
        end
    end
    % ensure conjugate symmetry of output
    a_four = 0.5*(a_four + conj(a_four(:,:,ik1p,ik2p,ik3p)));

    %% compute gradient of phi with respect to process weights
    if nargout < 2
        return
    end
    % phi = sum(a_four .* conj(t_four), [1 3 4 5])
    %     = sum( ifftn(a_four) .* conj(ifftn(t_four)), [1 3 4 5])

    % compute gradient of phi with respect to process weights
    gradphi = zeros(3, T, obj.n_x(1), obj.n_x(2), obj.n_x(3)); % 3,T,n1,n2,n3
    for t = 1 : T
        % compute test function in physical space for t-th realisation
        t_phys = zeros(3, 1, obj.n_x(1), obj.n_x(2), obj.n_x(3)); % 3,1,n1,n2,n3
        for i = 1 : 3
            t_phys(i,1,:,:,:) = ifftn(t_four(i,t,:,:,:)); % n1,n2,n3
        end

        % compute gradient of phi with respect to process weights for t-th realisation in physical space
        for j = 1 : 3
            u_j         = ifftn(u_four(j,t,:,:,:)); % 1,1,n1,n2,n3
            for i = 1 : 3
                % compute contribution to gradient from term t_i u_j d(du_i/dx_j)/du_phys
                u_times_t           = u_j .* t_phys(i,1,:,:,:); % 1,1,n1,n2,n3
                u_times_t           = fftn(u_times_t);
                u_times_t           = u_times_t .* conj(Dx{j});
                u_times_t           = ifftn(u_times_t);
                gradphi(i,t,:,:,:)  = gradphi(i,t,:,:,:) + u_times_t;
            end
        end

        for i = 1 : 3
            for j = 1 : 3
                % compute contribution to gradient from term t_i du_i/dx_j d(u_j)/du_phys
                % differentiate velocity component i in direction j
                dui_dxj             = ifftn(u_four(i,t,:,:,:).* Dx{j}); % n1,n2,n3
                gradphi(j,t,:,:,:)  = gradphi(j,t,:,:,:) + t_phys(i,1,:,:,:) .* dui_dxj;
            end
        end

        % Fourier transform gradient back to Fourier space
        for j = 1 : 3
            gradphi(j,t,:,:,:) = fftn(gradphi(j,t,:,:,:)); % n1,n2,n3
        end
    end
    % ensure conjugate symmetry of output
    gradphi = 0.5*(gradphi + conj(gradphi(:,:,ik1p,ik2p,ik3p)));
    gradphi = conj(gradphi); % take complex conjugate to get correct sign for gradient
end