function R = skew(Omega)
	% R = skew(Omega)
	% 
	% create a skew symmetric cross-product matrix from 3x1 vector Omega
	%
	% R	= [0 -Omega(3) Omega(2);
	%	   Omega(3) 0 -Omega(1);
	%	   -Omega(2) Omega(1) 0];
	%
	% if Omega is an array of size 3 x M x N x ...
	% then the result is vectorised over the first dimension of Omega
	% and R(:,:,n) = skew(Omega(:,n))
	%
	% R has the property that R*x = cross(Omega,x)	

	if isvector(Omega)
		R	= [0 -Omega(3) Omega(2);
			   Omega(3) 0 -Omega(1);
			   -Omega(2) Omega(1) 0];
	else
		% vectorised implementation over first dimension of Omega
        %{
		sz		= size(Omega);
		Omega	= shiftdim(Omega, -1);
		R		= bsxfun(@times, [0 0 0; 0 0 -1; 0 1 0], Omega(1,1,:)) ...
				+ bsxfun(@times, [0 0 1; 0 0 0; -1 0 0], Omega(1,2,:)) ...
				+ bsxfun(@times, [0 -1 0; 1 0 0; 0 0 0], Omega(1,3,:));
		R		= reshape(R, [3 3 sz(2:end)]);
        %}
        sz      = size(Omega);
        Omega   = shiftdim(Omega,-1);
        N       = prod(sz(2:end));
        R       = zeros(3,3,N);
        R(3,2,:)= +Omega(1,1,:);
        R(2,3,:)= -Omega(1,1,:);
        R(1,3,:)= +Omega(1,2,:);
        R(3,1,:)= -Omega(1,2,:);
        R(2,1,:)= +Omega(1,3,:);
        R(1,2,:)= -Omega(1,3,:);
        R       = reshape(R, [3 3 sz(2:end)]);
	end
end